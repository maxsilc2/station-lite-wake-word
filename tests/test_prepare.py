"""Проверки tools/prepare.py на синтетических данных: без моделей и сети."""
import csv
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TESTS = Path(__file__).resolve().parent
TOOLS = TESTS.parent / "tools"
sys.path.insert(0, str(TOOLS))
import prepare

RATE = 16000
LEVEL_0_1 = 0.1 / np.sqrt(2)  # RMS синуса амплитуды 0.1 — уровень эталонного pos_real


def tone(seconds, amp, rate=RATE, channels=1):
    t = np.arange(int(seconds * rate)) / rate
    x = amp * np.sin(2 * np.pi * 440.0 * t)
    return np.stack([x, x], axis=1) if channels == 2 else x


def noise(seconds, amp, seed):
    return amp * np.random.default_rng(seed).uniform(-1, 1, int(seconds * RATE))


def burst_in_noise(start, length, amp=0.1, noise_amp=0.002, total=3.0, seed=7):
    """Фон-шум и тон-слово в позиции start (с), длиной length (с)."""
    x = noise(total, noise_amp, seed)
    i0, n = int(start * RATE), int(length * RATE)
    x[i0:i0 + n] += tone(length, amp)
    return x


def write(path, audio, rate=RATE):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, rate)


def run_prepare(data, out):
    return subprocess.run(
        [sys.executable, str(TOOLS / "prepare.py"), "--data", str(data), "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8",
    )


def snapshot(out):
    return {
        p.relative_to(out).as_posix(): hashlib.md5(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*")) if p.is_file()
    }


class PrepareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="prepare-test-"))
        cls.data = cls.tmp / "data"
        d = cls.data
        for name in ("p1", "p2", "p3"):
            write(d / "pos_real/train" / f"{name}.wav", tone(1.0, 0.1))
        write(d / "pos_real/train/short.wav", tone(0.01, 0.1))  # 160 отсчётов — короче 25 мс
        write(d / "pos_real/test/stereo22.wav", tone(1.0, 0.1, rate=22050, channels=2), rate=22050)
        write(d / "pos_synth/train/voice-a-0_000001.wav", tone(1.0, 0.3, rate=22050), rate=22050)
        write(d / "pos_synth/test/voice-b-0_000002.wav", tone(1.0, 0.05, rate=22050), rate=22050)
        write(d / "neg_synth/train/voice-a-0_000003.wav", tone(1.0, 0.2, rate=22050), rate=22050)
        for name, amp in (("h1", 0.02), ("h2", 0.04), ("h3", 0.06)):
            write(d / "neg_hard/train" / f"{name}.wav", tone(1.0, amp))
        write(d / "neg_hard/train/silent.wav", np.zeros(RATE))  # без речи — пропуск
        speech_train = {"crowd-train-00001_a.wav": 0.2, "farfield-train-00002_b.wav": 0.5}
        speech_test = {"crowd-test-00000_c.wav": 0.1, "farfield-test-00000_d.wav": 0.3,
                       "crowd-test-00000_e.wav": 0.2}
        for name, amp in speech_train.items():
            write(d / "neg_speech/train" / name, tone(1.0, amp))
        for name, amp in speech_test.items():
            write(d / "neg_speech/test" / name, tone(1.0, amp))
        write(d / "neg_room/train/room1.wav", noise(10.0, 0.05, seed=1))  # 3 куска + хвост 1 с
        write(d / "neg_room/test/room2.wav", noise(7.0, 0.05, seed=2))    # 2 куска + хвост 1 с
        cls.speech_test_inputs = {n: d / "neg_speech/test" / n for n in speech_test}
        cls.speech_train_inputs = {n: d / "neg_speech/train" / n for n in speech_train}

        cls.out_a = cls.tmp / "out_a"
        cls.out_b = cls.tmp / "out_b"
        cls.first = run_prepare(d, cls.out_a)
        cls.snap_first = snapshot(cls.out_a)
        cls.second = run_prepare(d, cls.out_a)
        cls.snap_second = snapshot(cls.out_a)
        cls.third = run_prepare(d, cls.out_b)
        cls.snap_third = snapshot(cls.out_b)
        with open(cls.out_a / "manifest.csv", encoding="utf-8", newline="") as f:
            cls.rows = list(csv.DictReader(f))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_runs_succeed(self):
        for run in (self.first, self.second, self.third):
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_manifest_columns_and_order(self):
        with open(self.out_a / "manifest.csv", encoding="utf-8", newline="") as f:
            header = next(csv.reader(f))
        self.assertEqual(header, ["path", "label", "group", "source", "split", "word_s", "word_e"])
        order = [g for g, _ in prepare.GROUPS]
        groups = [r["group"] for r in self.rows]
        self.assertEqual(groups, sorted(groups, key=order.index))
        for group in order:
            part = [(prepare.SPLITS.index(r["split"]), r["path"]) for r in self.rows if r["group"] == group]
            self.assertEqual(part, sorted(part), group)
        for r in self.rows:
            self.assertTrue((self.out_a / r["path"]).is_file(), r["path"])
            self.assertIn(r["split"], ("train", "test"))
            self.assertIn(r["label"], ("pos", "neg"))

    def test_sources(self):
        by_path = {r["path"]: r for r in self.rows}
        self.assertEqual(by_path["sets/neg_speech/train/crowd-train-00001_a.wav"]["source"],
                         "neg_speech:crowd-train-00001")
        self.assertEqual(by_path["sets/pos_synth/train/voice-a-0_000001.wav"]["source"],
                         "pos_synth:voice-a-0")
        self.assertEqual(by_path["sets/pos_real/train/p1.wav"]["source"], "pos_real")

    def test_16k_mono(self):
        for r in self.rows:
            info = sf.info(self.out_a / r["path"])
            self.assertEqual(info.samplerate, 16000, r["path"])
            self.assertEqual(info.channels, 1, r["path"])

    def test_pos_real_level_unchanged(self):
        for path in ("sets/pos_real/train/p1.wav", "sets/pos_real/test/stereo22.wav"):
            audio, _ = sf.read(self.out_a / path, dtype="float64")
            db = 20 * np.log10(np.sqrt(np.mean(audio ** 2)) / LEVEL_0_1)
            self.assertLess(abs(db), 0.1, path)

    def test_synth_at_reference_level(self):
        for path in ("sets/pos_synth/train/voice-a-0_000001.wav",
                     "sets/pos_synth/test/voice-b-0_000002.wav",
                     "sets/neg_synth/train/voice-a-0_000003.wav"):
            audio, _ = sf.read(self.out_a / path, dtype="float64")
            db = 20 * np.log10(prepare.speech_rms(audio) / LEVEL_0_1)
            self.assertLess(abs(db), 1.0, path)

    def test_speech_one_multiplier(self):
        hard = [prepare.plain_rms(sf.read(self.data / f"neg_hard/train/h{i}.wav", dtype="float64")[0])
                for i in (1, 2, 3)]
        test_levels = [prepare.plain_rms(sf.read(p, dtype="float64")[0]) for p in self.speech_test_inputs.values()]
        expected = np.median(hard) / np.median(test_levels)
        self.assertAlmostEqual(expected, 0.2, places=3)
        for split, inputs in (("train", self.speech_train_inputs), ("test", self.speech_test_inputs)):
            for name, src in inputs.items():
                audio, _ = sf.read(self.out_a / f"sets/neg_speech/{split}/{name}", dtype="float64")
                src_audio, _ = sf.read(src, dtype="float64")
                # PCM16 на выходе: отличие от x * множитель не больше одного отсчёта квантования
                self.assertLess(np.max(np.abs(audio - src_audio * expected)), 1 / 32768 + 1e-12, name)

    def test_neg_room_chunks(self):
        train = sorted((self.out_a / "sets/neg_room/train").glob("*.wav"))
        test = sorted((self.out_a / "sets/neg_room/test").glob("*.wav"))
        self.assertEqual(len(train), 3)
        self.assertEqual(len(test), 2)
        for f in train + test:
            self.assertEqual(sf.info(f).frames, 3 * RATE, f.name)

    def test_skipped_clips_absent(self):
        names = {Path(r["path"]).name for r in self.rows}
        self.assertNotIn("short.wav", names)
        self.assertNotIn("silent.wav", names)

    def test_repeatable(self):
        self.assertEqual(self.snap_first, self.snap_second)
        self.assertEqual(self.snap_first, self.snap_third)

    def test_quiet_pos_real_matches_direct_resample(self):
        tmp = Path(tempfile.mkdtemp(prefix="prepare-quiet-"))
        try:
            quiet = tmp / "data"
            # RMS 4e-5 при 48 кГц во float: тихий микрофон колонки
            write(quiet / "pos_real/train/quiet.wav", tone(1.0, 4e-5 * np.sqrt(2), rate=48000), rate=48000)
            out = tmp / "out"
            run = run_prepare(quiet, out)
            self.assertEqual(run.returncode, 0, run.stderr)
            src, _ = sf.read(quiet / "pos_real/train/quiet.wav", dtype="float64")
            direct = resample_poly(src, 1, 3)
            got, rate = sf.read(out / "sets/pos_real/train/quiet.wav", dtype="float64")
            self.assertEqual(rate, RATE)
            self.assertEqual(len(got), len(direct))
            self.assertLess(np.max(np.abs(got - direct)), 1e-7)
            self.assertNotIn("слишком громкая", run.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_word_columns_only_for_positives(self):
        for r in self.rows:
            if r["label"] == "neg":
                self.assertEqual((r["word_s"], r["word_e"]), ("", ""), r["path"])

    def test_synth_word_matches_file(self):
        # синтез: тишина 0,5 с в начале файла; тон 1 с в записи от 0,5 с до 1,5 с
        path = "sets/pos_synth/train/voice-a-0_000001.wav"
        row = next(r for r in self.rows if r["path"] == path)
        audio, rate = sf.read(self.out_a / path, dtype="float64")
        self.assertEqual(rate, RATE)
        start, end = prepare.find_word(audio, synth=True)
        self.assertAlmostEqual(float(row["word_s"]), start, places=3)
        self.assertAlmostEqual(float(row["word_e"]), end, places=3)
        self.assertLess(abs(start - 0.5), 0.05)
        self.assertLess(abs(end - 1.5), 0.05)

    def test_live_word_missing_warns(self):
        run = self.run_with("nowords", {
            "pos_real/train/n1.wav": (noise(1.0, 0.002, seed=3), RATE),
            "pos_real/train/n2.wav": (noise(1.0, 0.002, seed=4), RATE),
            "pos_real/train/n3.wav": (noise(1.0, 0.002, seed=5), RATE),
        })
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("место слова pos_real: найдено у 0, не найдено у 3", run.stdout)
        self.assertIn("ВНИМАНИЕ: место слова не найдено у 3 из 3 pos_real", run.stdout)

    def test_live_word_found_no_warning(self):
        run = self.run_with("words", {
            "pos_real/train/w1.wav": (burst_in_noise(1.0, 0.3), RATE),
            "pos_real/train/w2.wav": (burst_in_noise(0.5, 0.4, seed=8), RATE),
        })
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("место слова pos_real: найдено у 2, не найдено у 0", run.stdout)
        self.assertNotIn("место слова не найдено", run.stdout)

    def test_gen_tts_stops_on_existing_wav(self):
        tmp = Path(tempfile.mkdtemp(prefix="gen-tts-"))
        try:
            wav = tmp / "pos_synth/test/record.wav"
            write(wav, tone(0.1, 0.1))
            before = snapshot(tmp)
            # --words указывает на несуществующий файл: проверка папок должна сработать раньше
            run = subprocess.run(
                [sys.executable, str(TOOLS / "gen_tts.py"), "--voices", str(tmp), "--words",
                 str(tmp / "missing.json"), "--out", str(tmp)],
                capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("уже есть записи", run.stderr)
            self.assertNotIn("piper", run.stderr.lower())
            self.assertEqual(snapshot(tmp), before)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_golos_stops_on_existing_wav(self):
        tmp = Path(tempfile.mkdtemp(prefix="golos-"))
        try:
            write(tmp / "neg_speech/train/crowd-train-00000_x.wav", tone(0.1, 0.1))
            before = snapshot(tmp)
            # --golos указывает на несуществующую папку: проверка папок должна сработать раньше чтения архивов
            run = subprocess.run(
                [sys.executable, str(TOOLS / "golos.py"), "--golos", str(tmp / "no-such-golos"),
                 "--out", str(tmp)],
                capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("уже есть записи", run.stderr)
            self.assertEqual(snapshot(tmp), before)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def run_with(self, name, spec):
        tmp = Path(tempfile.mkdtemp(prefix=f"prepare-{name}-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        for rel, (audio, rate) in spec.items():
            write(tmp / "data" / rel, audio, rate=rate)
        return run_prepare(tmp / "data", tmp / "out")

    def test_gain_falls_back_to_pos_real(self):
        run = self.run_with("pos", {
            "pos_real/train/p1.wav": (tone(1.0, 0.1), RATE),
            "pos_real/train/p2.wav": (tone(1.0, 0.1), RATE),
            "neg_speech/test/a.wav": (tone(1.0, 0.1), RATE),
            "neg_speech/test/b.wav": (tone(1.0, 0.3), RATE),
            "neg_speech/test/c.wav": (tone(1.0, 0.2), RATE),
        })
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("нет neg_hard: медиана RMS pos_real/train", run.stdout)
        gain = float(re.search(r"Множитель neg_speech: (\S+)", run.stdout).group(1))
        # числитель 0,1/sqrt(2), знаменатель медиана neg_speech/test 0,2/sqrt(2)
        self.assertAlmostEqual(gain, 0.5, places=4)

    def test_gain_target_rms_when_no_neg_hard_and_pos_real(self):
        run = self.run_with("target", {
            "neg_speech/test/a.wav": (tone(1.0, 0.1), RATE),
            "neg_speech/test/b.wav": (tone(1.0, 0.3), RATE),
            "neg_speech/test/c.wav": (tone(1.0, 0.2), RATE),
        })
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("нет neg_hard и pos_real/train: целевой RMS", run.stdout)
        gain = float(re.search(r"Множитель neg_speech: (\S+)", run.stdout).group(1))
        self.assertAlmostEqual(gain, 0.0005 / (0.2 / np.sqrt(2)), places=5)

    def test_loud_live_group_warns(self):
        run = self.run_with("loud", {"pos_real/train/p.wav": (tone(1.0, 0.2), RATE)})
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("ВНИМАНИЕ: pos_real слишком громкая (RMS", run.stdout)
        self.assertIn("Нужен исходный звук канала vqe_0", run.stdout)

    def test_foreign_sets_refused(self):
        out_c = self.tmp / "out_c"
        foreign = out_c / "sets" / "foreign.txt"
        foreign.parent.mkdir(parents=True)
        foreign.write_text("чужой файл\n", encoding="utf-8")
        run = run_prepare(self.data, out_c)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("создана не этим скриптом", run.stderr)
        self.assertTrue(foreign.is_file())


class FindWordTest(unittest.TestCase):
    def test_live_word_in_noise_within_0_1_s(self):
        start, end = prepare.find_word(burst_in_noise(1.0, 0.3), synth=False)
        self.assertLess(abs(start - 1.0), 0.1)
        self.assertLess(abs(end - 1.3), 0.1)

    def test_quiet_word_4_db_above_background_is_none(self):
        bg_power = 0.002 ** 2 / 3  # мощность uniform(-0,002; 0,002)
        amp = np.sqrt(2 * bg_power * (10 ** 0.4 - 1))  # тон даёт +4 дБ над фоном
        x = noise(3.0, 0.002, seed=11)
        x[RATE:RATE + int(0.3 * RATE)] += tone(0.3, amp)
        self.assertIsNone(prepare.find_word(x, synth=False))

    def test_two_parts_with_0_1_s_pause_merge(self):
        x = burst_in_noise(1.0, 0.3)
        x[int(1.4 * RATE):int(1.4 * RATE) + int(0.3 * RATE)] += tone(0.3, 0.1)
        start, end = prepare.find_word(x, synth=False)
        self.assertLess(abs(start - 1.0), 0.1)
        self.assertLess(abs(end - 1.7), 0.1)

    def test_two_equal_parts_with_0_5_s_pause_is_none(self):
        x = burst_in_noise(1.0, 0.3)
        x[int(1.8 * RATE):int(1.8 * RATE) + int(0.3 * RATE)] += tone(0.3, 0.1)
        self.assertIsNone(prepare.find_word(x, synth=False))

    def test_second_part_25_db_quieter_is_found(self):
        x = burst_in_noise(1.0, 0.3)
        x[int(1.8 * RATE):int(1.8 * RATE) + int(0.3 * RATE)] += tone(0.3, 0.1 * 10 ** (-25 / 20))
        start, end = prepare.find_word(x, synth=False)
        self.assertLess(abs(start - 1.0), 0.1)
        self.assertLess(abs(end - 1.3), 0.1)

    def test_short_burst_is_none(self):
        self.assertIsNone(prepare.find_word(burst_in_noise(1.0, 0.15), synth=False))

    def test_pure_noise_is_none(self):
        self.assertIsNone(prepare.find_word(noise(2.0, 0.002, seed=9), synth=False))

    def test_synth_span_first_to_last_loud_frame(self):
        x = np.zeros(2 * RATE)
        x[RATE // 2:RATE] = tone(0.5, 0.2)
        start, end = prepare.find_word(x, synth=True)
        self.assertLess(abs(start - 0.5), 0.03)
        self.assertLess(abs(end - 1.0), 0.03)


if __name__ == "__main__":
    unittest.main()
