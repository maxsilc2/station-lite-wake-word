"""Дообучение всей сети модели активации на своих записях, кроме нормализации входа (cmvn).

python tools/train.py --base work/base/acoustic_model.nnet --manifest work/manifest.csv --out work/run
    [--epochs 32] [--steps 280] [--patience 8] [--device cuda|cpu]

Манифест: path (абсолютный или относительно папки манифеста), label (pos/neg), group, source, split.
Обучается часть split=train; она делится на обучение и валидацию поровну по (label, source).
"""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch.nn import functional as F
from torchaudio.compliance import kaldi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval import events  # noqa: E402
from nnet3_reader import read_nnet  # noqa: E402
import tnet as tn  # noqa: E402

SR = 16000
SEED = 1201
GAIN = 32.0  # канал vqe_0 колонки очень тихий, поэтому вход умножается на 32
RATIO = 6
THRESHOLDS = np.r_[np.linspace(0, 1, 1001), np.nextafter(1.0, np.inf)]
GROUPS = ("pos_real", "pos_synth", "neg_speech", "neg_hard", "neg_synth", "neg_room")
# состав батча: 8 позитивов в начале, затем 48 негативов
LAYOUT = [("pos_real", 4), ("pos_synth", 4), ("neg_speech", 32), ("neg_hard", 6), ("neg_synth", 8), ("neg_room", 2)]


class BatchedNet(tn.TNet):
    """Каузальные операции TNet с независимой нулевой историей у каждого клипа."""

    def apply_ops(self, x, start, stop):
        for kind, p in self.ops[start:stop]:
            if kind == "fixed_bias_first":
                x = x - self.params_[p["idx"]]
            elif kind == "bias":
                x = x + self.params_[p["idx"]]
            elif kind == "scale":
                x = x * self.params_[p["idx"]]
            elif kind == "affine":
                x = F.linear(x, self.params_[p["idx_w"]], self.params_[p["idx_b"]])
            elif kind == "gconv":
                w = self.params_[p["idx_w"]]
                x = F.conv1d(F.pad(x.transpose(1, 2).contiguous(), (w.shape[-1] - 1, 0)),
                             w[:, None, :], self.params_[p["idx_b"]],
                             groups=w.shape[0]).transpose(1, 2)
            elif kind == "relu":
                x = F.relu(x)
            else:
                raise ValueError(kind)
        return x


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def train_boundary(model):
    head = len(model.ops) - 2
    affines = [i for i, (kind, _) in enumerate(model.ops) if kind == "affine"]
    assert affines[-1] == head and model.ops[-1][0] == "softmax"
    start = affines[0]
    for p in model.parameters():
        p.requires_grad_(False)
    for _, op in model.ops[start:head + 1]:
        for k in ("idx", "idx_w", "idx_b"):
            if k in op:
                model.params_[op[k]].requires_grad_(True)
    return start, head


class Frontend:
    def __init__(self, device):
        self.device = device
        self.window = kaldi._feature_window_function("povey", 400, 0.42,
                                                     torch.device("cpu"), torch.float32).to(device)
        mel, _ = kaldi.get_mel_banks(40, 512, SR, 20, 0, 100, -500, 1)
        self.mel = F.pad(mel, (0, 1)).T.contiguous().to(device)

    def __call__(self, wavs):
        lengths = np.array([(len(w) - 400) // 160 + 1 for w in wavs])
        if np.any(lengths < 1):
            raise SystemExit("Клип короче 25 мс")
        max_samples = 160 * (lengths.max() - 1) + 400
        batch = np.zeros((len(wavs), max_samples), dtype=np.float32)
        for index, wav in enumerate(wavs):
            size = min(len(wav), max_samples)
            batch[index, :size] = wav[:size]
        x = torch.from_numpy(batch).to(self.device).mul_(GAIN).clamp_(-1, 1)
        frames = x.unfold(-1, 400, 160)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        previous = torch.cat([frames[..., :1], frames[..., :-1]], dim=-1)
        frames = (frames - 0.97 * previous) * self.window
        spectrum = torch.fft.rfft(frames, n=512, dim=-1).abs().square()
        feats = (spectrum @ self.mel).clamp_min(torch.finfo(torch.float32).eps).log()
        return feats, lengths


@lru_cache(maxsize=2048)
def load_audio(path):
    wav, sr = sf.read(path, dtype="float32")
    if sr != SR or wav.ndim != 1:
        raise SystemExit(f"{path}: нужен моно-файл 16 кГц")
    return wav


def augment(wav, label, noise_paths, rng, gain_db=(-6, 6)):
    rate = int(rng.integers(90, 111))
    factor = math.gcd(rate, 100)
    wav = resample_poly(wav, 100 // factor, rate // factor)
    delay = int(rng.integers(0, SR // 2 + 1))
    wav = np.pad(wav, (delay, SR // 2 - delay))
    if label == "pos" or rng.random() < 0.5:
        noise = load_audio(str(rng.choice(noise_paths[int(rng.integers(2))])))
        if len(noise) < len(wav):
            noise = np.tile(noise, -(-len(wav) // len(noise)))
        start = int(rng.integers(len(noise) - len(wav) + 1))
        noise = noise[start:start + len(wav)]
        wav_rms = float(np.sqrt(np.mean(wav ** 2)))
        noise_rms = float(np.sqrt(np.mean(noise ** 2)))
        if noise_rms > 0:
            wav += noise * (wav_rms / noise_rms) * 10 ** (-rng.uniform(0, 20) / 20)
    return wav * 10 ** (rng.uniform(*gain_db) / 20)


def stratify(rows, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"], row["source"]].append(row)
    train, val = [], []
    exact = {key: len(group) / 10 for key, group in groups.items()}
    allocation = {key: int(count) for key, count in exact.items()}
    remainder = round(len(rows) / 10) - sum(allocation.values())
    ranked = sorted(groups, key=lambda key: (allocation[key] - exact[key], key))
    for key in ranked[:remainder]:
        allocation[key] += 1
    for key, group in sorted(groups.items()):
        rng.shuffle(group)
        count = allocation[key]
        val.extend(group[:count])
        train.extend(group[count:])
    return train, val


def group_rows(train):
    return {g: [r["path"] for r in train if r["group"] == g] for g in GROUPS}


def plan_layout(groups):
    """Состав батча. Пустая группа отдаёт свои места соседней: pos_real <-> pos_synth,
    neg_hard -> neg_synth, neg_synth и neg_room -> neg_speech."""
    if not groups["neg_speech"]:
        raise SystemExit("В обучении нет речи (group neg_speech): без неё модель не обучить")
    if not groups["pos_real"] and not groups["pos_synth"]:
        raise SystemExit("В обучении нет позитивов (group pos_real или pos_synth)")
    counts = dict(LAYOUT)
    for empty, target in (("pos_real", "pos_synth"), ("pos_synth", "pos_real"),
                          ("neg_hard", "neg_synth"), ("neg_synth", "neg_speech"), ("neg_room", "neg_speech")):
        if not groups[empty]:
            counts[target] += counts[empty]
            counts[empty] = 0
    return [(group, counts[group]) for group, _ in LAYOUT if counts[group]]


def sample_batch(groups, layout, rng):
    noise_paths = (groups["neg_speech"], groups["neg_room"] or groups["neg_speech"])
    pairs = [(str(path), "pos" if group.startswith("pos_") else "neg")
             for group, count in layout for path in rng.choice(groups[group], size=count)]
    return [augment(load_audio(path), label, noise_paths, rng) for path, label in pairs]


def loss_for(logits, lengths):
    positive_clip_count = len(lengths) // (1 + RATIO)
    delta = logits[..., 1] - logits[..., 0]
    valid = torch.arange(delta.shape[-1], device=delta.device)[None, :] < torch.as_tensor(
        lengths, device=delta.device)[:, None]
    # Клип решается по его максимальной уверенности в классе слова.
    peak = delta.masked_fill(~valid, -torch.inf).amax(dim=1)
    loss_pos = F.softplus(-peak[:positive_clip_count]).mean()
    loss_neg = F.softplus(peak[positive_clip_count:]).mean()
    return (loss_pos + RATIO * loss_neg) / (1 + RATIO)


@torch.no_grad()
def cache_validation(rows, model, frontend, start):
    rows = sorted(rows, key=lambda r: sf.info(r["path"]).frames)
    for index in range(0, len(rows), 48):
        batch = rows[index:index + 48]
        wavs = [load_audio(r["path"]) for r in batch]
        feats, lens = frontend(wavs)
        prefix = model.apply_ops(feats, 0, start)
        yield batch, prefix.cpu(), lens, [len(w) / SR for w in wavs]


@torch.no_grad()
def validate(model, cache, start, head, device):
    real, synth, golos, seconds = [], [], [], 0.0
    for rows, feats, lengths, durations in cache:
        probs = model.apply_ops(feats.to(device), start, head + 1).softmax(-1)[..., 1]
        scores = F.max_pool1d(F.pad(probs[:, None], (59, 0), value=-torch.inf),
                              kernel_size=60, stride=1)[:, 0].cpu().numpy()
        for row, score, size, duration in zip(rows, scores, lengths, durations):
            score = score[:size].astype(np.float64)
            if row["label"] == "pos":
                (synth if row["group"] == "pos_synth" else real).append(float(score.max()))
            if row["group"] == "neg_speech":
                golos.append(score)
                seconds += duration
    if not golos:
        raise SystemExit("В валидации нет речи (neg_speech): порог подобрать нечем")
    if not real and not synth:
        raise SystemExit("В валидации нет позитивов (pos_real, pos_synth)")
    # Срабатывания считаются как в eval.py: первый кадр порога и мёртвое время 2 с (200 кадров).
    maxima = np.array([s.max() for s in golos])

    def count_events(thr):
        return sum(events(golos[i], thr, 200) for i in np.flatnonzero(maxima >= thr))

    low, high = 0, len(THRESHOLDS) - 1
    while low < high:
        mid = (low + high) // 2
        if count_events(THRESHOLDS[mid]) <= seconds / 3600:
            high = mid
        else:
            low = mid + 1
    threshold = float(THRESHOLDS[low])
    # На плато выбирается верхний порог с минимумом ложных: максимум из пойманных позитивов.
    all_pos = np.asarray(real + synth)
    caught = all_pos >= threshold
    if caught.any():
        index = np.searchsorted(THRESHOLDS, all_pos[caught].min(), side="right") - 1
        threshold = float(THRESHOLDS[index])
    return {
        "val_threshold": threshold,
        "val_caught": int(caught.sum()),
        "val_total": len(all_pos),
        "val_real_caught": int((np.asarray(real) >= threshold).sum()),
        "val_real_total": len(real),
        "val_synth_caught": int((np.asarray(synth) >= threshold).sum()),
        "val_synth_total": len(synth),
        "val_golos_hours": seconds / 3600,
        "val_golos_events": count_events(threshold),
        "val_golos_per_hour": count_events(threshold) * 3600 / seconds,
        "val_pos_median": float(np.median(all_pos)),
        "val_margin": float(np.quantile(all_pos, 0.1) - np.quantile(maxima, 0.999)),
    }


@torch.no_grad()
def verify_batch(model, frontend, train, device):
    wavs = list(islice((load_audio(r["path"]) for r in train if r["label"] == "pos"), 4))
    wavs += list(islice((load_audio(r["path"]) for r in train if r["group"] == "neg_speech"), 4))
    feats, lengths = frontend(wavs)
    probs = model.apply_ops(feats, 0, len(model.ops) - 1).softmax(-1)
    feat_delta = prob_delta = 0.0
    for wav, batch_feats, batch_probs, length in zip(wavs, feats, probs, lengths):
        ref = tn.fbank_feats(np.clip(wav * GAIN, -1, 1)).to(device)
        feat_delta = max(feat_delta, float((ref - batch_feats[:length]).abs().max()))
        prob_delta = max(prob_delta, float((model(ref) - batch_probs[:length]).abs().max()))
    print(f"Сверка обучающего прохода: максимум расхождения признаков={feat_delta:.3g}, "
          f"вероятностей={prob_delta:.3g}", flush=True)
    if feat_delta >= 0.01 or prob_delta >= 0.0001:
        raise SystemExit("Прямой проход обучения не совпадает с эталоном: обучение остановлено")


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Дообучение модели активации на своих записях.")
    ap.add_argument("--base", type=Path, required=True, help="acoustic_model.nnet заводской модели")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="новая папка результата обучения")
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=280)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if not args.base.is_file():
        raise SystemExit(f"Нет заводской модели: {args.base}")
    if not args.manifest.is_file():
        raise SystemExit(f"Нет манифеста: {args.manifest}")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Папка результата уже занята: {args.out}. Укажите новую (--out).")

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(SEED)
    base_dir = args.manifest.resolve().parent
    rows = []
    for r in read_csv(args.manifest):
        if r["split"] == "train":
            rows.append(dict(r, path=str(base_dir / r["path"])))
    train, val = stratify(rows, SEED)
    groups = group_rows(train)
    layout = plan_layout(groups)
    print("Группы обучения: " + ", ".join(f"{g} {len(groups[g])}" for g in GROUPS), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        write_csv(args.out / f"{name}.csv", part)
    model = BatchedNet.from_nnet(args.base).to(args.device)
    start, head = train_boundary(model)
    frontend = Frontend(args.device)
    verify_batch(model, frontend, train, args.device)

    rate = 0.001
    chosen = [p for p in model.parameters() if p.requires_grad]
    prefix = [kind for kind, _ in model.ops[:start]]
    assert prefix == ["fixed_bias_first", "scale"], prefix
    head_op = model.ops[head][1]
    head_params = [model.params_[head_op[k]] for k in ("idx_w", "idx_b")]
    head_ids = {id(p) for p in head_params}
    backbone = [p for p in chosen if id(p) not in head_ids]
    parameter_groups = [{"params": backbone, "lr": 1e-4}, {"params": head_params, "lr": rate}]
    microbatches = 2
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=1e-4)
    ordered = read_nnet(args.base)["ordered"]
    config = vars(args) | {
        "seed": SEED, "gain": GAIN, "batch_positive": 8, "batch_negative": 48,
        "layout": layout,
        "group_counts": {k: len(v) for k, v in groups.items()},
        "train_rows": len(train), "val_rows": len(val), "lr": rate,
        "optim": "AdamW", "trainable_params": sum(p.numel() for p in chosen),
        "loss_positive_pooling": "max_valid_frame", "loss_negative_pooling": "max_valid_frame",
        "trainable_ops": [n for n, _ in ordered[start:head + 1]],
        "trainable_components": [
            comp.name for (_, comp), (_, op) in zip(ordered[start:head + 1], model.ops[start:head + 1])
            if any(key in op for key in ("idx", "idx_w", "idx_b"))
        ],
        "lr_groups": [{"lr": group["lr"], "params": sum(p.numel() for p in group["params"])}
                      for group in parameter_groups],
        "microbatches_per_step": microbatches,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    cache = list(cache_validation(val, model, frontend, start))
    print(f"Кэш валидации готов, клипов: {len(val)}", flush=True)
    history, best, wait = [], None, 0
    for epoch in range(1, args.epochs + 1):
        now = time.monotonic()
        total = torch.zeros((), device=args.device)
        for step in range(args.steps):
            wavs = sample_batch(groups, layout, rng)
            positive_count = len(wavs) // (1 + RATIO)
            optimizer.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=args.device)
            for offset in range(microbatches):
                # Каждая часть батча имеет то же соотношение классов и даёт равный вклад.
                subset = wavs[offset:positive_count:microbatches]
                subset += wavs[positive_count + offset::microbatches]
                with torch.no_grad():
                    features, lengths = frontend(subset)
                    features = model.apply_ops(features, 0, start)
                loss = loss_for(model.apply_ops(features, start, head + 1), lengths) / microbatches
                loss.backward()
                step_loss += loss.detach()
            torch.nn.utils.clip_grad_norm_(chosen, 5.0)
            optimizer.step()
            total += step_loss
            if (step + 1) % 100 == 0:
                print(f"эпоха={epoch} шаг={step + 1}/{args.steps} потери={float(step_loss):.5f}", flush=True)
        row = {"epoch": epoch, "loss": float(total / args.steps),
               **validate(model, cache, start, head, args.device)}
        row["seconds"] = round(time.monotonic() - now, 2)
        score = (row["val_caught"], row["val_real_caught"], -row["val_golos_events"], row["val_margin"])
        row["best"] = int(best is None or score > best)
        if row["best"]:
            best, wait = score, 0
            torch.save(model.state_dict(), args.out / "best.tmp")
            (args.out / "best.tmp").replace(args.out / "best.pt")
            (args.out / "best.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        else:
            wait += 1
        history.append(row)
        write_csv(args.out / "curves.csv", history)
        print(json.dumps(row), flush=True)
        if wait >= args.patience:
            print(f"Ранняя остановка после эпохи {epoch}", flush=True)
            break
    (args.out / "training_complete").touch()


if __name__ == "__main__":
    main()
