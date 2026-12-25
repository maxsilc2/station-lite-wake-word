"""Синтез фраз своего слова и созвучных слов голосами Piper.

Пишет work/data/pos_synth/{train,test} и work/data/neg_synth/{train,test}.
Если голосов не меньше трёх, один голос (--holdout) целиком уходит в test: проверка идёт на голосе,
которого не было в обучении.
"""
import argparse
import json
import math
import random
import sys
import wave
from pathlib import Path

POS = ("{w}", "{w}!", "{w}?", "Эй, {w}", "{w}, включи музыку", "{w}, пауза", "Слушай, {w}")
SCALES = (0.8, 1.0, 1.2, 1.4)
SEED = 1201


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Синтез фраз слова вызова голосами Piper.")
    parser.add_argument("--voices", required=True, type=Path, help="папка с .onnx голосами Piper")
    parser.add_argument("--words", required=True, type=Path,
                        help='JSON: {"word": ["Томоэ", ...], "similar": ["домой", ...]}')
    parser.add_argument("--out", required=True, type=Path, help="куда писать, обычно work/data")
    parser.add_argument("--count", type=int, default=1500,
                        help="примерно фраз на каждую группу; меньше минимума одного прохода не делается")
    parser.add_argument("--holdout", help="имя голоса без .onnx, целиком в test; по умолчанию последний по имени")
    return parser.parse_args(argv)


def read_words(path):
    words = json.loads(path.read_text(encoding="utf-8"))
    if not words.get("word") or not words.get("similar"):
        raise SystemExit('В --words нужны непустые списки "word" и "similar"')
    return words["word"], words["similar"]


def check_empty(out):
    """Записи читателя не трогаем: если папка назначения не пуста, останавливаемся до всякой работы."""
    for group in ("pos_synth", "neg_synth"):
        for split in ("train", "test"):
            folder = out / group / split
            if folder.is_dir() and any(folder.glob("*.wav")):
                raise SystemExit(f"В {folder} уже есть записи: уберите их или укажите другую --out")


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    check_empty(args.out)
    forms, similar = read_words(args.words)

    paths = sorted(args.voices.glob("*.onnx"))
    if not paths:
        raise SystemExit(f"В {args.voices} нет голосов .onnx")
    names = [p.stem for p in paths]
    holdout = None
    if len(paths) >= 3:
        holdout = args.holdout or names[-1]
        if holdout not in names:
            raise SystemExit(f"Голоса {holdout} нет в {args.voices}: доступны {', '.join(names)}")
    else:
        print(f"Голосов {len(paths)} (меньше трёх): test останется пустым, проверка на незнакомом голосе невозможна")

    # piper импортируется здесь, чтобы --help работал без него
    from piper import PiperVoice
    from piper.config import SynthesisConfig

    phrases = {
        "pos": list(dict.fromkeys(t.format(w=w) for w in forms for t in POS)),
        "neg": similar,
    }
    voices = [(p, PiperVoice.load(p)) for p in paths]
    speakers_total = sum(v.config.num_speakers or 1 for _, v in voices)
    rng = random.Random(SEED)

    for label, texts in phrases.items():
        group = f"{label}_synth"
        for split in ("train", "test"):
            (args.out / group / split).mkdir(parents=True, exist_ok=True)
        repetitions = math.ceil(args.count / (speakers_total * len(SCALES) * len(texts)))
        index = 0
        for path, voice in voices:
            split = "test" if path.stem == holdout else "train"
            tag = path.stem.replace("_", "-")
            folder = args.out / group / split
            for speaker in range(voice.config.num_speakers or 1):
                for scale in SCALES:
                    for phrase in texts:
                        for rep in range(repetitions):
                            noise = 0.667 if rep == 0 else rng.uniform(0.5, 0.84)
                            noise_w = 0.8 if rep == 0 else rng.uniform(0.62, 0.98)
                            cfg = SynthesisConfig(
                                speaker_id=speaker, length_scale=scale,
                                noise_scale=noise, noise_w_scale=noise_w,
                            )
                            name = f"{tag}-{speaker}_{index:06d}.wav"
                            with wave.open(str(folder / name), "wb") as wf:
                                voice.synthesize_wav(phrase, wf, syn_config=cfg)
                            index += 1
            print(f"{group} {path.stem} -> {split}: всего {index}", flush=True)
        print(f"{group}: {index} файлов", flush=True)


if __name__ == "__main__":
    main()
