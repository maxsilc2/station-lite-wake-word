"""Сборка клипов для обучения: позитив и негатив собираются одинаково.

Слово вкладывается в фон комнаты, длина клипа берётся из распределения длин позитивов, края и громкость
выровнены. По длине, краю, громкости фона и цифровым нулям клип не отличить от негатива: отличает только слово.
В половине клипов поверх звука звучит чужая речь (neg_speech), громкость клипа — ±12 дБ: слово не должно
опознаваться по тому, что оно громче или тише, или по тому, что рядом кто-то говорит.

Манифест: path, label, group, word_s, word_e (место слова в секундах; пусто — не найдено).
"""
import math
import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
FRAME = SR // 40           # 25 мс, как в prepare.py
MAX_S = 6.5                # клип после смены скорости не длиннее
FADE = 0.015               # край вырезки и стык кусков фона
AFTER = (0.1, 1.0)         # звук после слова
BEFORE = (4.5, 0.5, 0.15)  # до слова 0–4,5 с; в 15 % клипов 0–0,5 с
WORD_S = 1.1               # обычная длина слова: негатив-речь берёт не больше
LIVE_AS_IS = 0.5           # доля живых позитивов со словом позже 0,5 с, которые берутся как есть
GAIN_DB = (-12, 12)
MIX_SHARE = 0.5            # доля клипов с чужой речью
MIX_SNR = (0, 20)          # на сколько дБ чужая речь тише речи клипа
SPEED = (90, 110)          # скорость, %
MIN_PAIRS = 20
TABLE = ((0.6, 33.5), (1.4, 26.9), (2.5, 20.8), (5.9, 12.6), (24.6, 3.8))  # фон в 1/32768, слово/фон в дБ
LENGTH_DRAWS = 20000
LENGTH_SEED = 1201


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def speech_rms(audio):
    """Как в prepare.py: кадры по 25 мс, тихие (ниже −25 дБ от самого громкого) не считаются. None — речи нет."""
    if len(audio) < FRAME:
        return None
    frames = audio[: len(audio) // FRAME * FRAME].reshape(-1, FRAME)
    levels = np.sqrt(np.mean(frames ** 2, axis=1))
    threshold = max(float(levels.max()) * 10 ** (-25 / 20), 1e-6)
    active = levels[levels >= threshold]
    if active.size == 0:
        return None
    return float(np.sqrt(np.mean(active ** 2)))


@lru_cache(maxsize=2048)
def load_audio(path):
    wav, sr = sf.read(path, dtype="float32")
    if sr != SR or wav.ndim != 1:
        raise SystemExit(f"{path}: нужен моно-файл 16 кГц")
    return wav


@lru_cache(maxsize=None)
def frames_of(path):
    info = sf.info(path)
    if info.samplerate != SR or info.channels != 1:
        raise SystemExit(f"{path}: нужен моно-файл 16 кГц")
    return info.frames


@lru_cache(maxsize=None)
def file_loud(path):
    """Громкость речи всей записи: по ней выравнивается вырезка из неё."""
    wav = load_audio(path)
    loud = speech_rms(wav)
    return rms(wav) if loud is None else loud


def read_part(path, start, end):
    wav, _ = sf.read(path, start=int(round(start * SR)), stop=int(round(end * SR)), dtype="float32")
    return wav


def fade(x, end):
    n = min(int(FADE * SR), len(x) // 2)
    ramp = np.linspace(0, 1, n + 2, dtype=np.float32)[1:-1]
    x[:n] *= ramp
    if end:
        x[len(x) - n:] *= ramp[::-1]
    return x


def _join(a, b):
    """Стык кусков фона: переход FADE."""
    k = min(int(FADE * SR), len(a) // 2, len(b) // 2)
    ramp = np.linspace(0, 1, k, dtype=np.float32)
    return np.concatenate([a[:len(a) - k], a[len(a) - k:] * (1 - ramp) + b[:k] * ramp, b[k:]])


def _num(value):
    return None if value in ("", None) else float(value)


def typed_row(row):
    return dict(row, word_s=_num(row["word_s"]), word_e=_num(row["word_e"]))


def word_marks(word, frames):
    """Кадры по 10 мс: слово должно сработать в [a, b); срабатывание в [0, bg), то есть до слова, — ошибка."""
    ws, we, full = word
    if full:
        return 0, frames, 0
    b = max(min(int(round((we + 0.3) * 100)), frames), 1)
    a = min(int(round(ws * 100)), b - 1)
    bg = min(max(int(round((ws - 0.1) * 100)), 0), a)
    return a, b, bg


def measure_levels(rows):
    """Пары (фон, отношение слово/фон) по pos_real с найденным местом и звуком до слова не меньше 0,3 с."""
    pairs = []
    for row in rows:
        ws, we = row["word_s"], row["word_e"]
        if ws is None or ws - 0.1 < 0.3:
            continue
        wav = load_audio(row["path"])
        loud = speech_rms(wav[int(round(ws * SR)):int(round(we * SR))])
        background = rms(wav[:int(round((ws - 0.1) * SR))])
        if loud is None or background <= 0:
            continue
        pairs.append((background, loud / background))
    if len(pairs) >= MIN_PAIRS:
        return np.array(pairs), f"измерено по pos_real: {len(pairs)} пар"
    table = [(fon / 32768, 10 ** (db / 20)) for fon, db in TABLE]
    return np.array(table), f"встроенная таблица: измерено {len(pairs)} пар, нужно {MIN_PAIRS}"


class Clips:
    """Сборка клипа по строке манифеста. Строки train — как в манифесте, со словами."""

    def __init__(self, train_rows):
        self.groups = defaultdict(list)
        for row in train_rows:
            row = typed_row(row)
            self.groups[row["group"]].append(row)
        self.room = sorted(row["path"] for row in self.groups["neg_room"])
        if not self.room:
            print("Предупреждение: нет neg_room: слова кладутся в шум, запишите фон комнаты",
                  file=sys.stderr, flush=True)
        self.levels, self.levels_source = measure_levels(self.groups["pos_real"])
        self.lengths = self._fit_lengths()

    def _fit_lengths(self):
        """Длины позитивов по рецепту батча: pos_real и pos_synth поровну. Планов 20 000, звук не читается."""
        names = [g for g in ("pos_real", "pos_synth") if self.groups[g]]
        if not names:
            raise SystemExit("В обучении нет позитивов (group pos_real или pos_synth)")
        rng = np.random.default_rng(LENGTH_SEED)
        out = []
        for _ in range(LENGTH_DRAWS):
            rows = self.groups[names[int(rng.integers(len(names)))]]
            cap = MAX_S * int(rng.integers(SPEED[0], SPEED[1] + 1)) / 100
            out.append(self.plan_pos(rows[int(rng.integers(len(rows)))], rng, cap)["length"])
        return np.sort(np.array(out))

    def draw_length(self, rng, cap):
        n = int(np.searchsorted(self.lengths, cap, side="right"))
        return float(self.lengths[int(rng.integers(n))]) if n else cap

    @staticmethod
    def _gaps(size, rng, cap):
        before = rng.uniform(0, BEFORE[1] if rng.random() < BEFORE[2] else BEFORE[0])
        after = min(rng.uniform(*AFTER), max(cap - size, 0.0))
        return max(0.0, min(before, cap - size - after)), after

    def plan_pos(self, row, rng, cap):
        """План позитива без звука: что взять из файла и где слово в клипе; length — до смены скорости."""
        path, ws, we = row["path"], row["word_s"], row["word_e"]
        dur = frames_of(path) / SR
        if ws is None:
            body = min(dur, cap)
            before, after = self._gaps(body, rng, cap)
            total = before + body + after
            return {"kind": "lay", "path": path, "body": (0.0, body), "before": before, "after": after,
                    "word": (0.0, total, True), "length": total}
        if row["group"] == "pos_real" and ws >= 0.5 and rng.random() < LIVE_AS_IS:
            end = min(we + rng.uniform(*AFTER), dur)
            start = max(rng.uniform(0, ws), end - cap)
            return {"kind": "seg", "path": path, "body": (start, end),
                    "word": (ws - start, we - start, False), "length": end - start}
        if row["group"] == "pos_synth":
            body = (max(0.0, ws - 0.05), min(dur, we + 0.05))
        else:
            body = (rng.uniform(max(0.0, ws - 0.3), ws), min(dur, we + 0.05))
        size = body[1] - body[0]
        before, after = self._gaps(size, rng, cap)
        return {"kind": "lay", "path": path, "body": body, "before": before, "after": after,
                "word": (before + ws - body[0], before + we - body[0], False),
                "length": before + size + after}

    def plan_neg(self, row, rng, cap):
        path, group = row["path"], row["group"]
        dur = frames_of(path) / SR
        length = self.draw_length(rng, cap)
        if group == "neg_room":
            return {"kind": "room", "length": length}
        if group in ("neg_speech", "neg_synth"):
            # Речь на месте слова: длина клипа и фон после неё — как у позитивов, лишнее обрезается.
            after = min(rng.uniform(*AFTER), length / 3)
            room = length - after
            take = min(dur, max(min(WORD_S, room), room * rng.uniform(0, 1)))
            start = rng.uniform(0, dur - take) if dur > take else 0.0
            return {"kind": "lay", "path": path, "body": (start, start + take),
                    "before": length - after - take, "after": after}
        # Живое ложное берётся целиком: где именно колонка ошиблась, неизвестно, обрезка могла бы это место выкинуть.
        length = min(max(length, dur), cap)
        if dur > length:
            start = rng.uniform(0, dur - length)
            return {"kind": "seg", "path": path, "body": (start, start + length)}
        before = rng.uniform(0, length - dur)
        return {"kind": "lay", "path": path, "body": (0.0, dur), "before": before,
                "after": length - dur - before}

    def background(self, seconds, level, rng):
        """Фон нужной длины и громкости: куски neg_room подряд по порядку имён от случайного места."""
        n = int(round(seconds * SR))
        if not self.room:
            x = rng.standard_normal(n)
        else:
            i = int(rng.integers(len(self.room)))
            x = load_audio(self.room[i])
            x = x[int(rng.integers(max(len(x) // 2, 1))):]
            while len(x) < n:
                i = (i + 1) % len(self.room)
                x = _join(x, load_audio(self.room[i]))
            x = x[:n]
        return x * (level / max(rms(x), 1e-7))

    def lay(self, body, before, after, loud, rng):
        """Тело поверх фона сложением. Громкость тела — по случайной паре из levels; loud — речь всей записи.
        -> (звук, громкость тела в клипе)."""
        level, ratio = self.levels[int(rng.integers(len(self.levels)))]
        a = int(round(before * SR))
        n = a + len(body) + int(round(after * SR))
        out = self.background(n / SR, level, rng)
        target = level * math.sqrt(max(ratio ** 2 - 1, 1.0))
        out[a:a + len(body)] += fade(body.copy(), end=after > 0) * (target / max(loud, 1e-7))
        return out, target

    def mix_speech(self, x, loud, rng):
        """Чужая речь из neg_speech поверх клипа: её середина — в случайном месте клипа, лишнее за краями
        отбрасывается. loud — громкость речи клипа; чужая речь тише на MIX_SNR дБ."""
        row = self.groups["neg_speech"][int(rng.integers(len(self.groups["neg_speech"])))]
        speech = load_audio(row["path"])
        start = int(round(rng.uniform(0, len(x)))) - len(speech) // 2
        gain = loud / max(file_loud(row["path"]), 1e-7) * 10 ** (-rng.uniform(*MIX_SNR) / 20)
        part = fade(speech.copy(), end=True) * gain
        out = x.copy()
        lo, hi = max(start, 0), min(start + len(part), len(x))
        out[lo:hi] += part[lo - start:hi - start]
        return out

    def build(self, row, rng, rate=None, gain_db=GAIN_DB):
        """-> (звук float32, место слова (начало, конец, весь ли клип) в секундах; None у негатива)."""
        rate = int(rng.integers(SPEED[0], SPEED[1] + 1)) if rate is None else rate
        cap = MAX_S * rate / 100 - 0.001
        if row["label"] == "pos":
            plan = self.plan_pos(row, rng, cap)
        else:
            plan = self.plan_neg(row, rng, cap)
        word = plan.get("word")
        loud = None
        if plan["kind"] == "room":
            level = self.levels[int(rng.integers(len(self.levels))), 0]
            x = self.background(plan["length"], level, rng)
        elif plan["kind"] == "seg":
            x = read_part(plan["path"], *plan["body"])
            loud = file_loud(plan["path"])
        else:
            body = read_part(plan["path"], *plan["body"])
            x, loud = self.lay(body, plan["before"], plan["after"], file_loud(plan["path"]), rng)
        if plan["kind"] != "room" and self.groups.get("neg_speech") and rng.random() < MIX_SHARE:
            x = self.mix_speech(x, loud, rng)
        # Половина младшего разряда шума: точных нулей не остаётся ни в одной группе.
        x = x + (rng.random(len(x)) - 0.5) / 32768
        if rate != 100:
            f = math.gcd(rate, 100)
            x = resample_poly(x, 100 // f, rate // f)
            if word is not None:
                word = (word[0] * 100 / rate, word[1] * 100 / rate, word[2])
        x = x * 10 ** (rng.uniform(*gain_db) / 20)
        return x.astype(np.float32), word
