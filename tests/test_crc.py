"""Тесты подгонки crc. Модели Яндекса не нужны: крошечный nnet3 собирается здесь же."""
import os

import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from match_crc import folder_crc, match  # noqa: E402
from nnet3_reader import component_spans, read_nnet  # noqa: E402

EXTRA_FILES = {
    "flags.txt": b"thresholds 0.9\n",
    "words.txt": b"filler 0\nsample 1\n",
    "tts-timings-info/phones.txt": b"a 1\nb 2\n",
}


def _i32(value):
    return b"\x04" + struct.pack("<i", value)


def _f32(value):
    return b"\x04" + struct.pack("<f", value)


def _sim(rng, rows, cols):
    weights = rng.integers(-32768, 32768, size=(rows, cols), dtype=np.int64).astype("<i2")
    return b"SIM " + _i32(rows) + _i32(cols) + weights.tobytes()


def _fv(rng, n):
    values = rng.standard_normal(n).astype("<f4")
    return b"FV " + _i32(n) + values.tobytes()


def make_nnet(path, rng):
    """Три компонента: два Q16 (одна матрица 32×32, вторая 48×40 — самая большая) и масштаб."""
    graph = (b"input-node name=input dim=40\n"
             b"component-node name=n1 component=c1 input=input\n"
             b"component-node name=n2 component=c2 input=n1\n"
             b"component-node name=n3 component=c3 input=n2\n"
             b"output-node name=output input=n3\n")
    body = b"\x00B<Nnet3> " + graph + b"<NumComponents> " + _i32(3)
    body += (b"<ComponentName> c1 <Q16FixedAffineComponent> "
             b"<S> " + _f32(0.5) + b"<LinearParams> " + _sim(rng, 32, 32) +
             b"<BiasParams> " + _fv(rng, 32) + b"</Q16FixedAffineComponent> ")
    body += (b"<ComponentName> c2 <FixedScaleComponent> "
             b"<Scales> " + _fv(rng, 32) + b"</FixedScaleComponent> ")
    body += (b"<ComponentName> c3 <Q16FixedAffineComponent> "
             b"<S> " + _f32(0.25) + b"<LinearParams> " + _sim(rng, 48, 40) +
             b"<BiasParams> " + _fv(rng, 48) + b"</Q16FixedAffineComponent> ")
    body += b"</Nnet3> "
    Path(path).write_bytes(body)


def make_folder(root, rng):
    folder = Path(root)
    (folder / "tts-timings-info").mkdir(parents=True, exist_ok=True)
    make_nnet(folder / "acoustic_model.nnet", rng)
    for rel, data in EXTRA_FILES.items():
        (folder / rel).write_bytes(data)
    return folder


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob("*") if p.is_file()}


class MatchCrcTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="crc-test-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.rng = np.random.default_rng(12345)

    def test_random_targets(self):
        base = make_folder(os.path.join(self.tmp, "base"), self.rng)
        base_files = snapshot(base)
        base_nnet = base_files["acoustic_model.nnet"]
        spans = component_spans(base_nnet, read_nnet(base / "acoustic_model.nnet")["components"])
        payload_big = spans["c3"][2]["LinearParams"]
        size_big = 48 * 40
        big_range = range(payload_big, payload_big + 2 * size_big)

        targets = [int(t) for t in np.random.default_rng(7).integers(0, 2**32, size=20, dtype=np.uint64)]
        for i, target in enumerate(targets):
            with self.subTest(i=i, target=target):
                work = Path(self.tmp) / f"w{i}"
                shutil.copytree(base, work)
                changed = match(str(work), target)

                self.assertEqual(folder_crc(str(work)), target)
                self.assertLessEqual(changed, 64)
                after = snapshot(work)
                self.assertEqual(set(after), set(base_files))
                for rel in EXTRA_FILES:
                    self.assertEqual(after[rel], base_files[rel], rel)

                old_nnet = base_nnet
                new_nnet = after["acoustic_model.nnet"]
                self.assertEqual(len(new_nnet), len(old_nnet))
                diff = [p for p in range(len(old_nnet)) if old_nnet[p] != new_nnet[p]]
                self.assertEqual(len(diff), changed)
                for p in diff:
                    self.assertIn(p, big_range, "изменён байт вне матрицы c3")
                    self.assertEqual((p - payload_big) % 2, 0, "изменён старший байт веса")
                    self.assertEqual(old_nnet[p] ^ new_nnet[p], 1, "изменены не только младшие биты")
                self.assertEqual(read_nnet(work / "acoustic_model.nnet")["graph"]["output_node"], "output")

    def test_no_leftovers_in_folder(self):
        work = make_folder(os.path.join(self.tmp, "clean"), self.rng)
        match(str(work), folder_crc(str(work)) ^ 0x5A5A5A5A)
        self.assertEqual(sorted(snapshot(work)), sorted(list(EXTRA_FILES) + ["acoustic_model.nnet"]))


if __name__ == "__main__":
    unittest.main()
