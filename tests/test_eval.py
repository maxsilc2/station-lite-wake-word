"""Проверки eval.py и порога build_model.py. Без моделей Яндекса: всё на временных файлах."""
import csv
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_model  # noqa: E402
import eval as tomoe_eval  # noqa: E402


class EventsTest(unittest.TestCase):
    def test_dead_time_merges_hits_inside_it(self):
        sc = np.zeros(400)
        sc[[0, 199]] = 1.0          # 199 попадает в мёртвое время после 0
        self.assertEqual(tomoe_eval.events(sc, 0.5, 200), 1)

    def test_hit_exactly_after_dead_time_counts(self):
        sc = np.zeros(400)
        sc[[0, 200]] = 1.0
        self.assertEqual(tomoe_eval.events(sc, 0.5, 200), 2)

    def test_no_hits(self):
        self.assertEqual(tomoe_eval.events(np.zeros(10), 0.5, 200), 0)


class ManifestPathTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.sets = os.path.join(self.tmp, "sets", "pos_real")
        os.makedirs(self.sets)
        self.rel_wav = os.path.join(self.sets, "a.wav")
        self.abs_wav = os.path.join(self.tmp, "b.wav")
        for p in (self.rel_wav, self.abs_wav):
            open(p, "wb").close()

    def write_manifest(self, folder, rows):
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "manifest.csv")
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "label", "group", "source", "split"])
            writer.writeheader()
            writer.writerows(rows)
        return path

    def row(self, path, split="test"):
        return {"path": path, "label": "pos", "group": "pos_real", "source": "x", "split": split}

    def test_relative_path_is_resolved_from_manifest_folder(self):
        manifest = self.write_manifest(self.tmp, [self.row("sets/pos_real/a.wav")])
        rows = tomoe_eval.read_manifest(manifest, "test")
        self.assertEqual(rows[0]["path"], os.path.normpath(self.rel_wav))

    def test_absolute_path_is_kept(self):
        manifest = self.write_manifest(self.tmp, [self.row(self.abs_wav)])
        rows = tomoe_eval.read_manifest(manifest, "test")
        self.assertEqual(rows[0]["path"], os.path.normpath(self.abs_wav))

    def test_relative_manifest_path_from_current_folder(self):
        self.write_manifest(self.tmp, [self.row("sets/pos_real/a.wav")])
        old = os.getcwd()
        os.chdir(os.path.dirname(self.tmp))
        self.addCleanup(os.chdir, old)
        rows = tomoe_eval.read_manifest(os.path.join(os.path.basename(self.tmp), "manifest.csv"), "test")
        self.assertEqual(rows[0]["path"], os.path.normpath(self.rel_wav))

    def test_missing_manifest_gives_message(self):
        with self.assertRaises(SystemExit) as cm:
            tomoe_eval.read_manifest(os.path.join(self.tmp, "nope", "manifest.csv"), "test")
        self.assertIn("Нет манифеста", str(cm.exception))

    def test_missing_file_gives_message(self):
        manifest = self.write_manifest(self.tmp, [self.row("sets/pos_real/missing.wav")])
        with self.assertRaises(SystemExit) as cm:
            tomoe_eval.read_manifest(manifest, "test")
        self.assertIn("без файла", str(cm.exception))


class ThresholdTest(unittest.TestCase):
    def test_choose_threshold_from_best(self):
        self.assertEqual(build_model.choose_threshold(0.85, None), 0.85)

    def test_explicit_threshold_inside_interval(self):
        self.assertEqual(build_model.choose_threshold(1.5, 0.9), 0.9)

    def test_explicit_threshold_outside_interval_refused(self):
        for bad in (0.0, 1.0, 1.2, -0.1):
            with self.assertRaises(SystemExit):
                build_model.choose_threshold(0.85, bad)

    def test_val_threshold_at_or_above_one_refused(self):
        for value in (1.0, 1.0000000000000002):
            with self.assertRaises(SystemExit) as cm:
                build_model.choose_threshold(value, None)
            self.assertIn("Модель не различает слово и речь: порог не найден", str(cm.exception))
            self.assertIn("--threshold", str(cm.exception))

    def test_main_refuses_before_export(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        base, run, out = (os.path.join(tmp, n) for n in ("base", "run", "out"))
        os.makedirs(base)
        os.makedirs(run)
        for name in ("acoustic_model.nnet", "flags.txt", "words.txt"):
            open(os.path.join(base, name), "w").close()
        for name in ("best.pt", "config.json", "val.csv"):
            open(os.path.join(run, name), "w").close()
        with open(os.path.join(run, "best.json"), "w", encoding="utf-8") as handle:
            handle.write('{"val_threshold": 1.0000000000000002}')
        argv = ["build_model.py", "--base", base, "--run", run, "--out", out]
        with mock.patch.object(build_model, "export") as export, mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit) as cm:
                build_model.main()
        export.assert_not_called()
        self.assertIn("Нужны ещё записи или эпохи", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(out, "acoustic_model.nnet")))


if __name__ == "__main__":
    unittest.main()
