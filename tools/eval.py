"""Оценка модели на манифесте: пойманы ли позитивы и сколько ложных срабатываний.

python tools/eval.py --model work/model [--manifest work/manifest.csv] [--split test] [--device cuda|cpu]

Группы — по столбцу group:
  pos_real, pos_synth    — позитивы (сколько пойманы при пороге);
  neg_hard, neg_synth    — созвучные слова (файлы с ложным срабатыванием);
  neg_speech             — речь: ложные срабатывания в час (мёртвое время 2 с).
Вход умножается на 32: канал vqe_0 колонки очень тихий. Порог из flags.txt помечен в таблице.
Пути в манифесте — относительно папки манифеста либо абсолютные.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tnet as tn  # noqa: E402

GAIN = 32.0
FRAME_S = 0.01
DEAD_S = 2.0
THRESHOLDS = [0.5, 0.7, 0.8, 0.9, 0.93, 0.95, 0.97, 0.99]


def events(sc, thr, dead_frames):
    """Срабатывания: первый кадр >= thr, затем мёртвое время dead_frames кадров."""
    idx = np.flatnonzero(sc >= thr)
    n = 0
    i = 0
    while i < len(idx):
        n += 1
        nxt = idx[i] + dead_frames
        i = np.searchsorted(idx, nxt, side="left")
    return n


def read_manifest(manifest, split):
    """Строки нужного split; пути разрешаются относительно папки манифеста (абсолютные не меняются)."""
    if not os.path.isfile(manifest):
        raise SystemExit(f"Нет манифеста: {manifest}. Укажите --manifest или запускайте из папки, где лежит work/")
    base = os.path.dirname(os.path.abspath(manifest))
    with open(manifest, encoding="utf-8", newline="") as handle:
        rows = [dict(r, path=os.path.normpath(os.path.join(base, r["path"])))
                for r in csv.DictReader(handle) if r["split"] == split]
    if not rows:
        raise SystemExit(f"В манифесте нет строк с split={split}: {manifest}")
    for r in rows:
        if not os.path.isfile(r["path"]):
            raise SystemExit(f"В манифесте есть строка без файла: {r['path']}")
    return rows


def scores_for(model, flags, path, device):
    wav = tn.load_wav16k(path)
    x = np.clip(wav * GAIN, -1.0, 1.0).astype(np.float32)
    feats = tn.fbank_feats(x).to(device)
    with torch.no_grad():
        probs = model.forward_probs(feats)
        _, _, sc = tn.chen14_torch(probs, int(flags.get("w-smooth", 1)), int(flags.get("w-max", 60)), 1)
    return sc.cpu().numpy().astype(np.float64), len(wav) / 16000.0


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Оценка модели на манифесте.")
    ap.add_argument("--model", required=True, help="папка модели с acoustic_model.nnet и flags.txt")
    ap.add_argument("--manifest", default=os.path.join("work", "manifest.csv"),
                    help="манифест; по умолчанию work/manifest.csv от текущей папки")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    for name in ("acoustic_model.nnet", "flags.txt"):
        if not os.path.isfile(os.path.join(a.model, name)):
            raise SystemExit(f"В папке модели нет {name}: {a.model}")
    rows = read_manifest(a.manifest, a.split)

    flags = tn.read_flags(os.path.join(a.model, "flags.txt"))
    thr_main = float(flags["thresholds"].split(":")[0])
    dead_frames = int(round(DEAD_S / FRAME_S))
    model = tn.TNet.from_nnet(os.path.join(a.model, "acoustic_model.nnet")).to(a.device).eval()

    groups = ("pos_real", "pos_synth", "neg_hard", "neg_synth", "neg_speech")
    per = {g: [] for g in groups}
    seconds = 0.0
    for r in rows:
        if r["group"] not in per:
            continue
        sc, dur = scores_for(model, flags, r["path"], a.device)
        per[r["group"]].append((r["path"], float(sc.max()), sc))
        if r["group"] == "neg_speech":
            seconds += dur
    hours = seconds / 3600.0

    print(f"модель={a.model} split={a.split} устройство={a.device}")
    print(" ".join(f"{g}: {len(per[g])}" for g in groups) + f"; речь: {hours:.2f} ч")
    head = (f"{'порог':>8} {'живые':>12} {'синтет.':>12} {'файлы с ложным (hard+synth)':>30} "
            f"{'ложных/час (речь)':>19}")
    print(head)
    thresholds = sorted(set(THRESHOLDS + [thr_main]))
    for thr in thresholds:
        pc = sum(1 for _, mx, _ in per["pos_real"] if mx >= thr)
        sc_caught = sum(1 for _, mx, _ in per["pos_synth"] if mx >= thr)
        files = [mx for g in ("neg_hard", "neg_synth") for _, mx, _ in per[g]]
        files_hit = sum(1 for mx in files if mx >= thr)
        speech = sum(events(sc, thr, dead_frames) for _, _, sc in per["neg_speech"])
        per_hour = speech / hours if hours > 0 else math.nan
        mark = "  <- порог из flags.txt" if thr == thr_main else ""
        print(f"{thr:>8.3f} {pc:>5}/{len(per['pos_real']):<6} {sc_caught:>5}/{len(per['pos_synth']):<6} "
              f"{files_hit:>13}/{len(files):<16} {per_hour:>19.2f}{mark}")
    print("живые позитивы (файл: максимум уверенности):")
    for path, mx, _ in per["pos_real"]:
        print(f"  {os.path.basename(path)}  {mx:.4f}")


if __name__ == "__main__":
    main()
