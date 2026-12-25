"""Приводит записи work/data к 16 кГц моно и собирает work/sets и work/manifest.csv.

Громкость меняется только там, где записи не с микрофона колонки:
- pos_real, neg_hard, neg_room — не меняются (записи колонки);
- pos_synth, neg_synth — речь приводится к уровню, взятому из pos_real/train;
- neg_speech — один общий множитель для всех файлов Golos: числитель — медиана RMS neg_hard; нет neg_hard —
  медиана RMS pos_real/train; нет и его — целевой RMS 0,0005; делится на медиану RMS neg_speech/test.
Громкие живые записи (медиана RMS больше 0,005) дают предупреждение: похоже, запись уже усилена.
"""
import argparse
import csv
import shutil
import struct
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 16000
SEED = 1201
FRAME = RATE // 40
CHUNK = 3 * RATE
LEAD_SILENCE = RATE // 2
SYNTH_FALLBACK_RMS = 0.00134
GOLOS_TARGET_RMS = 0.0005
LOUD_RMS = 0.005
PEAK_LIMIT = 0.99
MARKER = ".prepare_marker"
SPLITS = ("train", "test")
GROUPS = (
    ("pos_real", "pos"),
    ("pos_synth", "pos"),
    ("neg_speech", "neg"),
    ("neg_hard", "neg"),
    ("neg_synth", "neg"),
    ("neg_room", "neg"),
)
SYNTH_GROUPS = ("pos_synth", "neg_synth")
SOURCE_BY_NAME = ("pos_synth", "neg_synth", "neg_speech")
FLOAT_GROUPS = SYNTH_GROUPS + ("pos_real", "neg_hard", "neg_room")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Подготовка клипов 16 кГц моно и манифеста.")
    parser.add_argument("--data", required=True, type=Path, help="папка work/data с группами")
    parser.add_argument("--out", required=True, type=Path, help="папка work (sets и manifest.csv)")
    return parser.parse_args(argv)


def load_mono(path):
    audio, rate = sf.read(path, dtype="float64", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != RATE:
        factor = gcd(rate, RATE)
        audio = resample_poly(audio, RATE // factor, rate // factor)
    return audio


def speech_rms(audio):
    """Уровень речи: кадры по 25 мс, тихие (ниже −25 дБ от самого громкого кадра) не считаются.
    None — клип короче 25 мс или без речевой энергии."""
    if len(audio) < FRAME:
        return None
    frames = audio[: len(audio) // FRAME * FRAME].reshape(-1, FRAME)
    levels = np.sqrt(np.mean(frames ** 2, axis=1))
    threshold = max(float(levels.max()) * 10 ** (-25 / 20), 1e-6)
    active = levels[levels >= threshold]
    if active.size == 0:
        return None
    return float(np.sqrt(np.mean(active ** 2)))


def plain_rms(audio):
    return float(np.sqrt(np.mean(audio ** 2)))


def write_float(path, audio):
    """WAV float32 без чанка PEAK: libsndfile пишет в него время записи, и md5 двух запусков разошлись бы."""
    data = np.asarray(audio, dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, RATE, RATE * 4, 4, 32)
    body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
            + b"data" + struct.pack("<I", len(data)) + data)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def inventory(data):
    found = {}
    for group, _ in GROUPS:
        for split in SPLITS:
            folder = data / group / split
            found[(group, split)] = sorted(folder.glob("*.wav")) if folder.is_dir() else []
    return found


def clear_previous(sets, manifest):
    if sets.exists():
        if not (sets / MARKER).is_file():
            raise SystemExit(f"{sets} создана не этим скриптом (нет файла {MARKER}); "
                             "её не трогаю, укажите другой --out")
        shutil.rmtree(sets)
        if manifest.exists():
            manifest.unlink()
    elif manifest.exists():
        raise SystemExit(f"{manifest} есть, а {sets} нет: не знаю, чей манифест; удалите его вручную")


def speech_levels(paths):
    levels = [speech_rms(load_mono(p)) for p in paths]
    return np.array([x for x in levels if x is not None])


def clip_rms(group, paths):
    """Плоский RMS годных клипов группы (после нарезки neg_room)."""
    values = []
    for path in paths:
        for _, clip in cut(group, path, load_mono(path)):
            if speech_rms(clip) is not None:
                values.append(plain_rms(clip))
    return values


def golos_gain(files):
    """Один множитель для всех neg_speech: числитель / медиана RMS neg_speech/test (или train, если test пуст).
    Числитель по порядку: медиана RMS neg_hard; нет его — медиана RMS pos_real/train; нет и его — GOLOS_TARGET_RMS.
    Возвращает (множитель или None, пояснение)."""
    ref_paths = files[("neg_speech", "test")] or files[("neg_speech", "train")]
    if not ref_paths:
        return None, "нет neg_speech"
    ref = clip_rms("neg_speech", ref_paths)
    if not ref:
        raise SystemExit("В neg_speech нет годных клипов для множителя")
    ref_median = float(np.median(ref))
    hard = clip_rms("neg_hard", files[("neg_hard", "train")] + files[("neg_hard", "test")])
    if hard:
        target, why = float(np.median(hard)), "медиана RMS neg_hard"
    else:
        pos = clip_rms("pos_real", files[("pos_real", "train")])
        if pos:
            target, why = float(np.median(pos)), "нет neg_hard: медиана RMS pos_real/train"
        else:
            target, why = GOLOS_TARGET_RMS, "нет neg_hard и pos_real/train: целевой RMS"
    return target / ref_median, f"{why} {target:.6g} / медиана RMS neg_speech {ref_median:.6g}"


def loudness_warnings(files):
    """Живые записи должны быть тихими (канал vqe_0). Громкая медиана — предупреждение, не остановка."""
    for group in ("pos_real", "neg_hard", "neg_room"):
        values = clip_rms(group, files[(group, "train")] + files[(group, "test")])
        if values and float(np.median(values)) > LOUD_RMS:
            print(f"ВНИМАНИЕ: {group} слишком громкая (RMS {float(np.median(values)):.6g}): "
                  "похоже, запись уже усилена. Нужен исходный звук канала vqe_0, см. README")


def cut(group, path, audio):
    if group != "neg_room":
        return [(path.name, audio)]
    return [(f"{path.stem}_{k:04d}.wav", audio[k * CHUNK:(k + 1) * CHUNK])
            for k in range(len(audio) // CHUNK)]


def fit_synth(clip, level, target):
    scale = target / level
    peak = float(np.max(np.abs(clip)))
    limited = scale * peak > PEAK_LIMIT
    if limited:
        scale = PEAK_LIMIT / peak
    return np.pad(clip * scale, LEAD_SILENCE), limited


def source_of(group, name):
    if group in SOURCE_BY_NAME:
        return f"{group}:{name.split('_')[0]}"
    return group


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if not args.data.is_dir():
        raise SystemExit(f"Нет папки с записями: {args.data}")
    sets = args.out / "sets"
    manifest = args.out / "manifest.csv"
    clear_previous(sets, manifest)
    sets.mkdir(parents=True)
    (sets / MARKER).write_text("создано tools/prepare.py\n", encoding="utf-8")

    files = inventory(args.data)
    if not any(files.values()):
        raise SystemExit(f"В {args.data} нет ни одного .wav в группах {', '.join(g for g, _ in GROUPS)}")
    if not files[("pos_real", "train")] and not files[("pos_real", "test")]:
        print("ВНИМАНИЕ: нет pos_real — качество на живом голосе будет хуже")
    elif not files[("pos_real", "test")]:
        print("ВНИМАНИЕ: pos_real/test пуст — нечем честно проверить")

    levels = speech_levels(files[("pos_real", "train")])
    gain, gain_note = golos_gain(files)
    if gain is not None:
        print(f"Множитель neg_speech: {gain:.6g} ({gain_note})")
    loudness_warnings(files)
    if levels.size:
        print(f"Уровень синтеза: медиана pos_real/train = {np.median(levels):.6f}")
    else:
        print(f"Уровень синтеза: pos_real/train нет, взято {SYNTH_FALLBACK_RMS}")

    rng = np.random.default_rng(SEED)
    rows = []
    stats = {}
    for group, label in GROUPS:
        for split in SPLITS:
            n = seconds = skipped = limited = 0
            tail = 0.0
            for path in files[(group, split)]:
                audio = load_mono(path)
                if group == "neg_room":
                    tail += (len(audio) - len(audio) // CHUNK * CHUNK) / RATE
                for name, clip in cut(group, path, audio):
                    level = speech_rms(clip)
                    if level is None:
                        skipped += 1
                        continue
                    if group in SYNTH_GROUPS:
                        target = rng.choice(levels) if levels.size else SYNTH_FALLBACK_RMS
                        clip, was_limited = fit_synth(clip, level, target)
                        limited += was_limited
                    elif group == "neg_speech":
                        clip = clip * gain
                    target_path = sets / group / split / name
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    if group in FLOAT_GROUPS:
                        write_float(target_path, clip)
                    else:
                        # исходник 16-битный: PCM16 не занимает лишнего места и не теряет точности
                        sf.write(target_path, np.clip(clip, -1, 1), RATE, subtype="PCM_16")
                    n += 1
                    seconds += len(clip) / RATE
                    rows.append(dict(
                        path=f"sets/{group}/{split}/{name}", label=label, group=group,
                        source=source_of(group, name), split=split))
            stats[(group, split)] = dict(n=n, seconds=seconds, skipped=skipped,
                                         limited=limited, tail=tail)

    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "group", "source", "split"])
        for row in rows:
            writer.writerow([row["path"], row["label"], row["group"], row["source"], row["split"]])

    print(f"{'группа':<12} {'train':>6} {'test':>6} {'часов':>8}")
    for group, _ in GROUPS:
        train, test = stats[(group, "train")], stats[(group, "test")]
        hours = (train["seconds"] + test["seconds"]) / 3600
        print(f"{group:<12} {train['n']:>6} {test['n']:>6} {hours:>8.2f}")
    for (group, split), s in stats.items():
        if s["skipped"] or s["limited"] or s["tail"]:
            print(f"{group}/{split}: пропущено {s['skipped']} (короче 25 мс или без речи), "
                  f"ограничено по пику {s['limited']}, хвост neg_room отброшен {s['tail']:.1f} с")
    print(f"Манифест: {manifest}, строк {len(rows)}")

    neg_test_hours = stats[("neg_speech", "test")]["seconds"] / 3600
    if files[("neg_speech", "test")] and neg_test_hours < 1:
        print(f"ВНИМАНИЕ: neg_speech/test меньше 1 ч ({neg_test_hours:.2f} ч)")


if __name__ == "__main__":
    main()
