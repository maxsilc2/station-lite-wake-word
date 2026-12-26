"""Проверки tools/clips.py и loss_for из tools/train.py. Без моделей и видеокарты: всё на временных файлах."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import clips as cl  # noqa: E402
import train  # noqa: E402

SR = 16000
GROUPS = ("pos_real", "pos_synth", "neg_speech", "neg_hard", "neg_synth", "neg_room")


def noise(rng, seconds, rms):
    x = rng.standard_normal(int(round(seconds * SR)))
    return (x * (rms / np.sqrt(np.mean(x ** 2)))).astype(np.float32)


def tone(seconds, rms):
    t = np.arange(int(round(seconds * SR))) / SR
    return (np.sqrt(2) * rms * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def make_rows(folder):
    """Короткие синтетические записи всех шести групп. Слово — громкий тон 0,6 с с 0,5 с."""
    rng = np.random.default_rng(7)
    rows = []

    def add(group, label, name, wav, word=None):
        path = os.path.join(folder, name)
        sf.write(path, wav, SR, subtype="FLOAT")
        ws, we = ("", "") if word is None else (str(word[0]), str(word[1]))
        rows.append({"path": path, "label": label, "group": group, "source": group, "split": "train",
                     "word_s": ws, "word_e": we})

    for i in range(3):
        add("pos_real", "pos", f"real{i}.wav",
            np.concatenate([noise(rng, 0.5, 0.001), tone(0.6, 0.3), noise(rng, 0.9, 0.001)]), (0.5, 1.1))
    for i in range(2):
        add("pos_synth", "pos", f"synth{i}.wav",
            np.concatenate([np.zeros(8000, np.float32), tone(0.6, 0.3), np.zeros(3200, np.float32)]), (0.5, 1.1))
    for i in range(3):
        add("neg_speech", "neg", f"speech{i}.wav", noise(rng, 4 + 2 * i, 0.05))
    add("neg_hard", "neg", "hard0.wav", noise(rng, 2.0, 0.05))
    add("neg_hard", "neg", "hard1.wav", noise(rng, 8.0, 0.05))
    add("neg_synth", "neg", "synth_neg.wav", noise(rng, 1.5, 0.05))
    for i in range(3):
        add("neg_room", "neg", f"room{i}.wav", noise(rng, 3.0, 0.001))
    return rows


def detect(wav):
    """Первый и последний отсчёт, где громкость выше 30 % пика клипа (слово — самое громкое место)."""
    loud = np.flatnonzero(np.abs(wav) > 0.3 * np.abs(wav).max())
    return loud[0] / SR, (loud[-1] + 1) / SR


class ClipsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.rows = make_rows(cls.tmp.name)
        cls.clips = cl.Clips(cls.rows)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_length_and_no_exact_zeros_in_every_group(self):
        rng = np.random.default_rng(1)
        for group in GROUPS:
            rows = self.clips.groups[group]
            for rate in (90, 110, None):
                for _ in range(15):
                    row = rows[int(rng.integers(len(rows)))]
                    wav, _ = self.clips.build(row, rng, rate=rate)
                    self.assertLessEqual(len(wav) / SR, 6.5, group)
                    self.assertEqual(int(np.sum(wav == 0)), 0, group)

    def test_word_place_after_speed_change_within_10_ms(self):
        # Одна пара громкости: слово в 300 раз громче фона, иначе фон из таблицы закрывает слово порогом.
        # Чужая речь здесь отключена: детектор ищет слово по самому громкому месту клипа.
        clips = cl.Clips(self.rows)
        clips.levels = np.array([[1e-4, 300.0]])
        checked = 0
        with mock.patch.object(cl, "MIX_SHARE", 0.0):
            for rate in (90, 100, 110):
                for seed in range(12):
                    rng = np.random.default_rng(seed)
                    row = clips.groups["pos_real"][seed % 3]
                    wav, word = clips.build(row, rng, rate=rate, gain_db=(0, 0))
                    start, end = detect(wav)
                    self.assertLess(abs(start - word[0]), 0.01, (rate, seed))
                    self.assertLess(abs(end - word[1]), 0.01, (rate, seed))
                    checked += 1
        self.assertEqual(checked, 36)

    def test_mix_speech_keeps_length(self):
        rng = np.random.default_rng(5)
        x = noise(rng, 2.0, 0.01)
        out = self.clips.mix_speech(x, 0.05, rng)
        self.assertEqual(len(out), len(x))
        self.assertFalse(np.array_equal(out, x))

    def test_mixed_speech_is_0_to_20_db_quieter_than_clip_speech(self):
        # Чужая речь — чистый тон: её громкость и пик точно известны. На тишине, без других звуков.
        tone_path = os.path.join(self.tmp.name, "mix_tone.wav")
        tone_wav = tone(1.0, 0.2)
        sf.write(tone_path, tone_wav, SR, subtype="FLOAT")
        clips = cl.Clips(self.rows)
        clips.groups["neg_speech"] = [{"path": tone_path, "label": "neg", "group": "neg_speech",
                                       "source": "tone", "split": "train", "word_s": "", "word_e": ""}]
        file_peak = float(np.abs(tone_wav).max())
        file_loud = cl.file_loud(tone_path)
        loud = 0.05
        levels = []
        for seed in range(50):
            rng = np.random.default_rng(seed)
            out = clips.mix_speech(np.zeros(6 * SR), loud, rng)
            out_peak = float(np.abs(out).max())
            levels.append(-20 * np.log10(out_peak * file_loud / (file_peak * loud)))
        self.assertGreaterEqual(min(levels), -0.05)
        self.assertLessEqual(max(levels), 20.05)
        self.assertGreater(max(levels) - min(levels), 1.0)

    def test_mix_share_half_for_speech_groups_never_for_room(self):
        original = cl.Clips.mix_speech
        calls = []

        def counting(self, x, loud, rng):
            calls.append(1)
            return original(self, x, loud, rng)

        rng = np.random.default_rng(11)
        shares = {}
        with mock.patch.object(cl.Clips, "mix_speech", counting):
            for group in ("pos_real", "pos_synth", "neg_speech", "neg_hard", "neg_synth", "neg_room"):
                rows = self.clips.groups[group]
                mixed = 0
                for _ in range(400):
                    before = len(calls)
                    self.clips.build(rows[int(rng.integers(len(rows)))], rng)
                    mixed += len(calls) > before
                shares[group] = mixed / 400
        self.assertEqual(shares["neg_room"], 0.0)
        for group in ("pos_real", "pos_synth", "neg_speech", "neg_hard", "neg_synth"):
            self.assertGreaterEqual(shares[group], 0.4, group)
            self.assertLessEqual(shares[group], 0.6, group)

    def test_word_marks_normal_full_and_at_start(self):
        self.assertEqual(cl.word_marks((0.5, 1.2, False), 500), (50, 150, 40))
        self.assertEqual(cl.word_marks((0.0, 2.0, True), 200), (0, 200, 0))
        self.assertEqual(cl.word_marks((0.0, 0.4, False), 100), (0, 70, 0))

    def test_no_neg_room_warns_and_still_builds(self):
        rows = [r for r in self.rows if r["group"] != "neg_room"]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            clips = cl.Clips(rows)
        self.assertIn("нет neg_room: слова кладутся в шум, запишите фон комнаты", err.getvalue())
        rng = np.random.default_rng(3)
        wav, word = clips.build(clips.groups["pos_real"][0], rng)
        self.assertGreater(len(wav), SR)
        self.assertIsNotNone(word)

    def test_few_pairs_use_builtin_table(self):
        self.assertTrue(self.clips.levels_source.startswith("встроенная таблица"))
        expected = [(fon / 32768, 10 ** (db / 20)) for fon, db in cl.TABLE]
        self.assertTrue(np.allclose(self.clips.levels, expected))


def peak_loss(delta_pos, marks):
    """Потери батча: один позитив с заданной разностью логитов и один негатив, который всегда тихий."""
    T = 40
    delta = torch.full((2, T), -4.0)
    for frame, value in delta_pos.items():
        delta[0, frame] = value
    logits = torch.zeros(2, T, 2)
    logits[..., 1] = delta / 2
    logits[..., 0] = -delta / 2
    return float(train.loss_for(logits, [T, T], [marks]))


class LossTest(unittest.TestCase):
    def test_peak_before_word_hurts_and_peak_in_window_helps(self):
        marks = (10, 20, 5)  # слово в [10, 20), фон до слова — [0, 5)
        base = peak_loss({}, marks)
        in_window = peak_loss({15: 4.0}, marks)
        before_word = peak_loss({2: 4.0}, marks)
        self.assertLess(in_window, base)
        self.assertGreater(before_word, base)


if __name__ == "__main__":
    unittest.main()
