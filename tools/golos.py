"""Отрицательные примеры речи из зеркала Golos (Sh1man/golos_opus) в work/data/neg_speech.

train — случайная выборка из crowd и farfield (seed 1), test — все файлы test.
Звук берётся как есть: 16 кГц, PCM16, громкость не меняется.
"""
import argparse
import io
import random
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
SEED = 1
KINDS = ("crowd", "farfield")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Golos → neg_speech, 16 кГц PCM16.")
    parser.add_argument("--golos", required=True, type=Path,
                        help="папка с crowd/ и farfield/ (зеркало golos_opus)")
    parser.add_argument("--out", required=True, type=Path, help="куда писать, обычно work/data")
    parser.add_argument("--train", type=int, default=20000, help="сколько фраз взять из train")
    return parser.parse_args(argv)


def shard_paths(golos, split):
    return sorted(tar for kind in KINDS for tar in (golos / kind / split).glob("*.tar"))


def list_clips(tars):
    clips = []
    for tar in tars:
        with tarfile.open(tar) as archive:
            clips += [(tar, m.name) for m in archive.getmembers() if m.name.endswith(".opus")]
    return clips


def clip_name(tar, member):
    return f"{tar.parent.parent.name}-{tar.stem}_{Path(member).stem}.wav"


def write_clip(data, target):
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if rate != RATE:
        raise SystemExit(f"{target.name}: частота {rate} Гц, ожидалось {RATE}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    sf.write(target, np.clip(audio, -1, 1), RATE, subtype="PCM_16")
    return len(audio) / RATE


def write_clips(clips, folder):
    jobs = {}
    for tar, member in clips:
        jobs.setdefault(tar, {})[member] = folder / clip_name(tar, member)
    seconds = 0.0
    for tar, targets in jobs.items():
        with tarfile.open(tar) as archive:
            for member in archive.getmembers():
                target = targets.get(member.name)
                if target is not None:
                    seconds += write_clip(archive.extractfile(member).read(), target)
    return seconds


def check_empty(out):
    """Записи читателя не трогаем: если папка назначения не пуста, останавливаемся до чтения архивов."""
    for split in ("train", "test"):
        folder = out / "neg_speech" / split
        if folder.is_dir() and any(folder.glob("*.wav")):
            raise SystemExit(f"В {folder} уже есть записи: уберите их или укажите другую --out")


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    check_empty(args.out)
    train_tars = shard_paths(args.golos, "train")
    test_tars = shard_paths(args.golos, "test")
    if not train_tars or not test_tars:
        raise SystemExit(f"В {args.golos} нет архивов .tar в crowd/ или farfield/ (train и test)")

    train_clips = list_clips(train_tars)
    if args.train > len(train_clips):
        raise SystemExit(f"В train всего {len(train_clips)} фраз, запрошено {args.train}")
    picked = sorted(random.Random(SEED).sample(train_clips, args.train))

    for split, clips in (("train", picked), ("test", list_clips(test_tars))):
        folder = args.out / "neg_speech" / split
        folder.mkdir(parents=True, exist_ok=True)
        seconds = write_clips(clips, folder)
        written = len(list(folder.glob("*.wav")))
        print(f"neg_speech/{split}: файлов {written}, длительность {seconds / 3600:.2f} ч", flush=True)


if __name__ == "__main__":
    main()
