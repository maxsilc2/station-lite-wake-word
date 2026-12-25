"""Тесты deploy/station.py. «Колонка» — временная папка, команды идут через sh, перезапуск подменён функцией.

Нужен sh (на Windows — из Git). Без него тесты пропускаются.
"""
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "deploy"))
sys.path.insert(0, str(ROOT / "tests"))

import station  # noqa: E402
from match_crc import folder_crc  # noqa: E402
from test_crc import make_folder, snapshot  # noqa: E402

REAL_RESTART = station.restart_platformd
ALISA = {"type": "activation/alisa", "path": "/system/vendor/quasar/spotter_models/activation/alisa", "crc": "5"}


class StationTest(unittest.TestCase):
    def setUp(self):
        if shutil.which("sh") is None:
            self.skipTest("нет sh (на Windows возьмите его из Git)")
        self.root = Path(tempfile.mkdtemp(prefix="station-test-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.work = Path(tempfile.mkdtemp(prefix="station-work-"))
        self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)

        saved_root = station.ROOT
        station.ROOT = self.root.as_posix()
        self.addCleanup(setattr, station, "ROOT", saved_root)

        self.restart_calls = []
        self.on_restart = None

        def fake_restart(paths):
            self.restart_calls.append(list(paths))
            if self.on_restart is not None:
                self.on_restart()
            return True, "Колонка загрузила модель."

        patcher = mock.patch.object(station, "restart_platformd", fake_restart)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.station_dir = self.root / "data/quasar/data/spotter_model"
        self.registry = self.root / "data/quasar/data/spotter.json"
        self.registry.parent.mkdir(parents=True)
        self.installed = self.root / "data/opt/wakeword/installed"
        log = self.root / "bkupgrade/data/quasar/daemons_logs/maind.log"
        log.parent.mkdir(parents=True)
        log.write_text("2026-12-25 10:00 createComponent created ACTIVATION /data/quasar/data/spotter_model/yandex-a\n",
                       encoding="utf-8")
        self.model = self.work / "model"
        make_folder(self.model, np.random.default_rng(4242))

    def add_slot(self, name, seed):
        folder = self.station_dir / name
        make_folder(folder, np.random.default_rng(seed))
        return {"type": "activation/yandex", "path": f"/data/quasar/data/spotter_model/{name}",
                "crc": str(folder_crc(str(folder)))}

    def write_registry(self, models):
        self.registry.write_text(json.dumps({"models": models}, ensure_ascii=False, indent=2), encoding="utf-8")

    def cli(self, *args):
        out = io.StringIO()
        code = 0
        with redirect_stdout(out):
            try:
                station.main(["--ssh", "sh -c", *args])
            except SystemExit as exc:
                if isinstance(exc.code, str):
                    out.write(exc.code)
                    code = 1
                else:
                    code = exc.code or 0
        return code, out.getvalue()

    def drop_model_files(self, folder):
        return {k: v for k, v in folder.items() if k != "crc.txt"}

    def test_pull_copies_slot_byte_for_byte(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry, ALISA])
        out = self.work / "base"
        code, text = self.cli("pull", "--out", str(out))
        self.assertEqual(code, 0, text)
        self.assertEqual(self.drop_model_files(snapshot(out)), snapshot(self.station_dir / "yandex-a"))
        self.assertEqual((out / "crc.txt").read_text(encoding="utf-8").strip(), entry["crc"])

    def test_pull_refuses_crc_mismatch(self):
        entry = self.add_slot("yandex-a", 1)
        entry["crc"] = str(int(entry["crc"]) ^ 1)
        self.write_registry([entry])
        out = self.work / "base"
        code, text = self.cli("pull", "--out", str(out))
        self.assertNotEqual(code, 0)
        self.assertIn("колонка считает сумму", text)
        self.assertFalse(out.exists())

    def test_empty_registry_message(self):
        self.write_registry([ALISA])
        code, text = self.cli("pull", "--out", str(self.work / "base"))
        self.assertNotEqual(code, 0)
        self.assertIn(station.MISSING_MODEL, text)

    def test_two_slots_need_crc_then_pull_one(self):
        first = self.add_slot("yandex-a", 1)
        second = self.add_slot("yandex-b", 2)
        self.write_registry([first, second])
        code, text = self.cli("pull", "--out", str(self.work / "base"))
        self.assertNotEqual(code, 0)
        self.assertIn("--crc", text)
        out = self.work / "second"
        code, text = self.cli("pull", "--out", str(out), "--crc", second["crc"])
        self.assertEqual(code, 0, text)
        self.assertEqual(self.drop_model_files(snapshot(out)), snapshot(self.station_dir / "yandex-b"))

    def test_install_sets_our_model_and_keeps_registry(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry, ALISA])
        slot_dir = self.station_dir / "yandex-a"
        original = snapshot(slot_dir)
        registry_before = self.registry.read_bytes()

        code, text = self.cli("status")
        self.assertEqual(code, 0, text)
        self.assertIn("без отметки об установке (заводская или поставлена другим способом)", text)

        code, text = self.cli("install", str(self.model))
        self.assertEqual(code, 0, text)
        self.assertEqual(self.registry.read_bytes(), registry_before)
        now = snapshot(slot_dir)
        self.assertEqual(folder_crc(str(slot_dir)), int(entry["crc"]))
        self.assertNotEqual(now["acoustic_model.nnet"], original["acoustic_model.nnet"])
        self.assertEqual(now["flags.txt"], (self.model / "flags.txt").read_bytes())
        self.assertEqual(now["words.txt"], (self.model / "words.txt").read_bytes())
        self.assertEqual(now["tts-timings-info/phones.txt"], original["tts-timings-info/phones.txt"])
        self.assertEqual(self.installed.read_text(encoding="utf-8").split(),
                         [entry["crc"], hashlib.md5(now["acoustic_model.nnet"]).hexdigest()])
        self.assertEqual(self.restart_calls, [[entry["path"]]])
        self.assertIn("наша модель на месте", text)

        backup = self.root / "data/opt/wakeword/backup" / entry["crc"]
        self.assertEqual(snapshot(backup / "model"), original)
        self.assertTrue((backup / "spotter.json").is_file())

        code, text = self.cli("status")
        self.assertEqual(code, 0, text)
        self.assertIn("своя модель", text)
        self.assertIn("совпадает", text)
        self.assertIn("бэкап заводской: есть", text)

    def test_second_install_keeps_factory_backup(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry])
        original = snapshot(self.station_dir / "yandex-a")
        self.assertEqual(self.cli("install", str(self.model))[0], 0)
        code, text = self.cli("install", str(self.model))
        self.assertEqual(code, 0, text)
        backup = self.root / "data/opt/wakeword/backup" / entry["crc"] / "model"
        self.assertEqual(snapshot(backup), original)
        self.assertEqual(len(self.installed.read_text(encoding="utf-8").splitlines()), 1)

    def test_rollback_restores_bytes(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry, ALISA])
        original = snapshot(self.station_dir / "yandex-a")
        registry_before = self.registry.read_bytes()
        self.assertEqual(self.cli("install", str(self.model))[0], 0)
        code, text = self.cli("rollback")
        self.assertEqual(code, 0, text)
        self.assertEqual(snapshot(self.station_dir / "yandex-a"), original)
        self.assertFalse(self.installed.exists())
        self.assertEqual(self.registry.read_bytes(), registry_before)
        self.assertTrue((self.root / "data/opt/wakeword/backup" / entry["crc"] / "model").is_dir())
        self.assertEqual(len(self.restart_calls), 2)

    def test_failed_second_rename_restores_old_folder(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry])
        original = snapshot(self.station_dir / "yandex-a")
        registry_before = self.registry.read_bytes()
        real_run = station.run

        def second_move_fails(cmd, data=None):
            if cmd == "sh -s" and data and b"if ! mv" in data:
                data = re.sub(rb"if ! mv [^;]*; then", b"if ! false; then", data)
            return real_run(cmd, data)

        with mock.patch.object(station, "run", second_move_fails):
            code, text = self.cli("install", str(self.model))
        self.assertNotEqual(code, 0)
        self.assertIn("возвращена на место", text)
        self.assertEqual(snapshot(self.station_dir / "yandex-a"), original)
        self.assertEqual(sorted(p.name for p in self.station_dir.iterdir()), ["yandex-a"])
        self.assertEqual(self.registry.read_bytes(), registry_before)
        self.assertFalse(self.installed.exists())

    def test_two_slots_with_different_crc(self):
        first = self.add_slot("yandex-a", 1)
        second = self.add_slot("yandex-b", 2)
        self.write_registry([first, second])
        code, text = self.cli("install", str(self.model))
        self.assertEqual(code, 0, text)
        self.assertEqual(self.restart_calls, [[first["path"], second["path"]]])
        rows = self.installed.read_text(encoding="utf-8").splitlines()
        self.assertEqual(sorted(r.split()[0] for r in rows), sorted([first["crc"], second["crc"]]))
        for entry in (first, second):
            self.assertTrue((self.root / "data/opt/wakeword/backup" / entry["crc"] / "model").is_dir())
            self.assertEqual(folder_crc(str(self.station_dir / entry["path"].rsplit("/", 1)[1])), int(entry["crc"]))

    def test_modified_slot_stops_install(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry])
        (self.station_dir / "yandex-a" / "flags.txt").write_bytes(b"changed\n")
        before = snapshot(self.station_dir / "yandex-a")
        registry_before = self.registry.read_bytes()
        code, text = self.cli("install", str(self.model))
        self.assertNotEqual(code, 0)
        self.assertIn("уже подменена", text)
        self.assertEqual(snapshot(self.station_dir / "yandex-a"), before)
        self.assertEqual(self.registry.read_bytes(), registry_before)
        self.assertFalse(self.installed.exists())
        self.assertFalse((self.root / "data/opt/wakeword/backup").exists())

    def test_registry_rewritten_in_other_format_is_ok(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry, ALISA])

        def rewrite():
            data = json.loads(self.registry.read_text(encoding="utf-8"))
            data["models"] = list(reversed(data["models"]))
            self.registry.write_text(json.dumps(data, indent=4, ensure_ascii=True) + "\n", encoding="utf-8")

        self.on_restart = rewrite
        code, text = self.cli("install", str(self.model))
        self.assertEqual(code, 0, text)
        self.assertIn("наша модель на месте", text)

    def test_slot_path_changed_after_restart_is_error(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry, ALISA])

        def move_slot():
            data = json.loads(self.registry.read_text(encoding="utf-8"))
            data["models"][0]["path"] = "/data/quasar/data/spotter_model/yandex-z"
            self.registry.write_text(json.dumps(data), encoding="utf-8")

        self.on_restart = move_slot
        code, text = self.cli("install", str(self.model))
        self.assertNotEqual(code, 0)
        self.assertIn("Запись слота в spotter.json изменилась", text)
        self.assertIn(f"путь {entry['path']} crc {entry['crc']}", text)
        self.assertIn("путь /data/quasar/data/spotter_model/yandex-z", text)

    def test_slot_crc_changed_after_restart_is_error(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry])

        def change_crc():
            data = json.loads(self.registry.read_text(encoding="utf-8"))
            data["models"][0]["crc"] = "12"
            self.registry.write_text(json.dumps(data), encoding="utf-8")

        self.on_restart = change_crc
        code, text = self.cli("install", str(self.model))
        self.assertNotEqual(code, 0)
        self.assertIn("crc 12", text)
        self.assertIn(f"crc {entry['crc']}", text)

    def test_status_labels(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry])
        self.assertEqual(self.cli("install", str(self.model))[0], 0)
        code, text = self.cli("status")
        self.assertIn("модель: своя модель", text)

        # Отметка есть, но модель ни наша, ни заводская.
        self.installed.write_text(f"{entry['crc']} {'0' * 32}\n", encoding="utf-8")
        code, text = self.cli("status")
        self.assertIn("модель: не наша и не заводская", text)

        # Отметки нет, модель совпадает с бэкапом: всё равно не «заводская» без отметки.
        self.assertEqual(self.cli("rollback")[0], 0)
        code, text = self.cli("status")
        self.assertIn("без отметки об установке", text)
        self.assertNotIn("модель: заводская", text)

        # Отметка есть и модель равна бэкапу — «заводская».
        self.installed.write_text(f"{entry['crc']} {'0' * 32}\n", encoding="utf-8")
        code, text = self.cli("status")
        self.assertIn("модель: заводская", text)

    def test_swap_message_when_slot_is_missing(self):
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry])
        real_run = station.run

        def both_moves_fail(cmd, data=None):
            if cmd == "sh -s" and data and b"if ! mv" in data:
                data = re.sub(rb"if ! mv [^;]*; then", b"if ! false; then", data)
                data = re.sub(rb"  mv [^\n]*\n  exit 1", b"  false\n  exit 1", data)
            return real_run(cmd, data)

        with mock.patch.object(station, "run", both_moves_fail):
            code, text = self.cli("install", str(self.model))
        self.assertNotEqual(code, 0)
        self.assertIn("папка слота не на месте, старая лежит в", text)
        self.assertIn(".old", text)
        self.assertFalse((self.station_dir / "yandex-a").exists())
        old = self.root / "data/opt/wakeword/stage" / f"{entry['crc']}.old"
        self.assertTrue(old.is_dir())
        self.assertEqual(snapshot(old), snapshot(self.root / "data/opt/wakeword/backup" / entry["crc"] / "model"))

    def test_restart_cooldown_and_process_count(self):
        if not os.path.exists("/proc/uptime"):
            self.skipTest("нужен /proc/uptime (колонка или Linux)")
        entry = self.add_slot("yandex-a", 1)
        self.write_registry([entry])
        stamp = self.root / "tmp/wakeword-restart"
        stamp.parent.mkdir(parents=True)
        stamp.write_text(str(int(float(Path("/proc/uptime").read_text().split()[0]))), encoding="utf-8")
        ok, message = REAL_RESTART([entry["path"]])
        self.assertFalse(ok)
        self.assertIn("Следующий — через", message)
        stamp.unlink()
        ok, message = REAL_RESTART([entry["path"]])
        self.assertFalse(ok)
        self.assertIn("Ожидался один процесс", message)


if __name__ == "__main__":
    unittest.main()
