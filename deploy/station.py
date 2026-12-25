"""Установка своей модели слова в слот споттера Станции Лайт (с root). Windows, macOS, Linux.

Колонка принимает папку модели, только если её crc совпадает с эталоном из реестра. Поэтому здесь
папка своей модели подгоняется под crc заводской (tools/match_crc.py), а spotter.json и quasar.cfg
не меняются: меняются только файлы внутри папки слота.

Команды:
  pull      скачать заводскую папку слота в work/base
  install   поставить свою модель в слот (бэкап заводской сохраняется)
  status    посмотреть состояние, ничего не меняя
  rollback  вернуть заводские файлы из бэкапа

Примеры:
  python deploy/station.py --ssh "ssh -p 2222 root@<IP>" pull --out work/base
  python deploy/station.py --ssh "ssh -p 2222 root@<IP>" install work/model
  python deploy/station.py --ssh "ssh -p 2222 root@<IP>" status

Адрес можно задать переменной STATION_SSH. Опции ssh в --ssh разбираются как shell-слова: путь с пробелами
берите в кавычки внутри строки.
"""
import argparse
import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from match_crc import folder_crc, match  # noqa: E402

# Для тестов: все пути на колонке идут от ROOT. На колонке ROOT пустой.
ROOT = os.environ.get("STATION_TEST_ROOT", "")
SSH = None

MODEL_ROOT = "/data/quasar/data/spotter_model/"
REGISTRY = "/data/quasar/data/spotter.json"
OPT = "/data/opt/wakeword"
BACKUP_DIR = OPT + "/backup"
STAGE_DIR = OPT + "/stage"
INSTALLED = OPT + "/installed"
RESTART_STAMP = "/tmp/wakeword-restart"
LOG_CANDIDATES = ("/bkupgrade/data/quasar/daemons_logs/maind.log", "/data/quasar/daemons_logs/maind.log")
ACTIVATION = "createComponent created ACTIVATION"
REQUIRED = ("acoustic_model.nnet", "flags.txt", "words.txt")
NNET = "acoustic_model.nnet"
DEFAULT_SLOT = "activation/yandex"
COOLDOWN_S = 600
WAIT_S = 180
POLL_S = 5
SAFE_PATH = re.compile(r"/[A-Za-z0-9_./-]+")
MD5_LINE = re.compile(r"([0-9a-f]{32}) [ *]\./(.+)")
MISSING_MODEL = "Колонка ещё не скачала модель «Яндекс». Выберите в приложении слово «Яндекс», подождите час и повторите."


def q(text):
    return shlex.quote(text)


def remote(path):
    return ROOT + path


def run(cmd, data=None):
    """Одна команда на колонке. cmd — одна строка (аргумент ssh), data — на stdin."""
    kwargs = {"input": data} if data is not None else {"stdin": subprocess.DEVNULL}
    proc = subprocess.run([*shlex.split(SSH), cmd], capture_output=True, **kwargs)
    return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", "replace")


def ok(cmd, data=None, what="Команда на колонке"):
    rc, out, err = run(cmd, data)
    if rc != 0:
        raise SystemExit(f"{what} не удалась (код {rc}): {err.strip() or 'нет вывода'}")
    return out


def sh_script(text, what):
    return ok("sh -s", text.encode("utf-8"), what)


def crc_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise SystemExit(f"В реестре нечитаемый crc: {value!r}")
    if not 0 <= number <= 0xFFFFFFFF:
        raise SystemExit(f"В реестре crc вне 32 бит: {value!r}")
    return number


def read_registry_bytes():
    return ok(f"cat {q(remote(REGISTRY))}", what="Чтение spotter.json")


def slots_of(registry, slot):
    """Записи слота в spotter.json: type == slot, путь внутри папки моделей споттера."""
    models = registry.get("models") if isinstance(registry, dict) else None
    if not isinstance(models, list):
        raise SystemExit("В spotter.json нет списка models")
    found = []
    for entry in models:
        if not isinstance(entry, dict) or entry.get("type") != slot:
            continue
        path = entry.get("path")
        if not isinstance(path, str) or not path.strip():
            continue
        path = path.strip().rstrip("/")
        if not path.startswith(MODEL_ROOT):
            continue
        if not SAFE_PATH.fullmatch(path) or any(p in ("", ".", "..") for p in path[1:].split("/")):
            raise SystemExit(f"Небезопасный путь модели в spotter.json: {path}")
        if "crc" not in entry:
            raise SystemExit(f"У слота {path} нет crc в spotter.json")
        found.append({"path": path, "crc": crc_int(entry["crc"])})
    if not found:
        raise SystemExit(MISSING_MODEL)
    return found


def read_slots(slot):
    raw = read_registry_bytes()
    try:
        registry = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise SystemExit("spotter.json не читается как JSON")
    return slots_of(registry, slot)


def list_files(path):
    out = ok(f"cd {q(remote(path))} && find . -type f", what=f"Чтение папки {path}")
    rels = []
    for line in out.decode("utf-8", "replace").splitlines():
        if not line.startswith("./"):
            raise SystemExit(f"Неожиданный вывод find: {line!r}")
        rels.append(line[2:])
    return sorted(rels)


def download(path, dest):
    """Копирует папку с колонки в локальную папку dest (байт в байт)."""
    dest.mkdir(parents=True, exist_ok=True)
    for rel in list_files(path):
        data = ok(f"cat {q(remote(path + '/' + rel))}", what=f"Скачивание {path}/{rel}")
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def upload(local_dir, path):
    """Копирует локальную папку на колонку в path (папка должна быть уже создана)."""
    base = remote(path)
    for file in sorted(p for p in Path(local_dir).rglob("*") if p.is_file()):
        rel = file.relative_to(local_dir).as_posix()
        target = base + "/" + rel
        ok(f"mkdir -p {q(posixpath.dirname(target))} && cat > {q(target)}", file.read_bytes(),
           what=f"Загрузка {rel}")


def remote_md5s(path):
    out = ok(f"cd {q(remote(path))} && find . -type f -exec md5sum {{}} \\;", what=f"md5 папки {path}")
    result = {}
    for line in out.decode("utf-8", "replace").splitlines():
        m = MD5_LINE.fullmatch(line)
        if not m:
            raise SystemExit(f"Неожиданный вывод md5sum: {line!r}")
        result[m.group(2)] = m.group(1)
    return result


def local_md5s(folder):
    result = {}
    for file in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        result[file.relative_to(folder).as_posix()] = hashlib.md5(file.read_bytes()).hexdigest()
    return result


def remote_exists(path):
    rc, _, _ = run(f"test -e {q(remote(path))}")
    return rc == 0


def read_installed():
    rc, out, _ = run(f"cat {q(remote(INSTALLED))}")
    rows = {}
    if rc != 0:
        return rows
    for line in out.decode("utf-8", "replace").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit():
            rows[int(parts[0])] = parts[1]
    return rows


def write_installed(rows):
    text = "".join(f"{crc} {md5}\n" for crc, md5 in sorted(rows.items()))
    tmp = remote(INSTALLED) + ".tmp"
    ok(f"mkdir -p {q(remote(OPT))} && cat > {q(tmp)} && mv {q(tmp)} {q(remote(INSTALLED))}",
       text.encode("utf-8"), what="Запись installed")


def activation_lines():
    """Строки ACTIVATION из журнала: сначала maind.log.1, потом maind.log (нулевые байты убраны)."""
    names = " ".join(q(remote(p)) for p in LOG_CANDIDATES)
    script = (
        f"for f in {names}; do\n"
        "  if [ -f \"$f\" ]; then\n"
        "    for g in \"$f.1\" \"$f\"; do\n"
        "      if [ -f \"$g\" ]; then tr -d '\\000' < \"$g\"; fi\n"
        "    done | grep -F " + q(ACTIVATION) + " || true\n"
        "    exit 0\n"
        "  fi\n"
        "done\n"
        "echo 'журнал maind.log не найден' >&2\n"
        "exit 3\n"
    )
    out = sh_script(script, "Чтение журнала maind.log")
    return out.decode("utf-8", "replace").splitlines()


def restart_platformd(paths):
    """Перезапускает maind --platformd и ждёт новую строку ACTIVATION с путём каждого слота.

    Возвращает (успех, сообщение). Перезапуск чаще раза в 600 с нельзя: после такого quasar_launcher2
    перестаёт поднимать maind. Метка времени — uptime колонки; метка из прошлой загрузки (больше текущего
    uptime) не ограничивает.
    """
    before = activation_lines()
    last = before[-1] if before else None
    script = (
        "now=$(awk '{print int($1)}' /proc/uptime) || exit 4\n"
        "then=0\n"
        f"if [ -f {q(remote(RESTART_STAMP))} ]; then then=$(cat {q(remote(RESTART_STAMP))}); fi\n"
        "if [ \"$then\" -le \"$now\" ] && [ $((now - then)) -lt " + str(COOLDOWN_S) + " ]; then\n"
        "  echo \"COOLDOWN $((" + str(COOLDOWN_S) + " - now + then))\"\n"
        "  exit 0\n"
        "fi\n"
        "n=0; pids=\"\"\n"
        "for proc in /proc/[0-9]*; do\n"
        "  exe=$(readlink \"$proc/exe\" 2>/dev/null) || continue\n"
        "  case \"$exe\" in */maind) ;; *) continue ;; esac\n"
        "  if tr '\\000' '\\n' < \"$proc/cmdline\" 2>/dev/null | grep -Fxq -e --platformd; then\n"
        "    pids=\"$pids ${proc##*/}\"; n=$((n + 1))\n"
        "  fi\n"
        "done\n"
        "if [ \"$n\" -ne 1 ]; then echo \"PIDS $n\"; exit 0; fi\n"
        f"mkdir -p {q(posixpath.dirname(remote(RESTART_STAMP)))}\n"
        f"echo \"$now\" > {q(remote(RESTART_STAMP))}\n"
        "kill $pids\n"
        "echo \"KILLED $pids\"\n"
    )
    answer = sh_script(script, "Перезапуск maind").decode("utf-8", "replace").splitlines()
    verdict = next((line.split() for line in answer if line.split()[:1] in (["COOLDOWN"], ["PIDS"], ["KILLED"])), None)
    if verdict is None:
        return False, "Колонка не ответила на перезапуск."
    if verdict[0] == "COOLDOWN":
        return False, (f"Перезапуск был меньше {COOLDOWN_S} с назад. Следующий — через {verdict[1]} с. "
                       "Файлы установлены, но модель подхватится только после перезапуска: "
                       f"повторите команду через {verdict[1]} с или перезагрузите колонку.")
    if verdict[0] == "PIDS":
        return False, (f"Ожидался один процесс maind --platformd, найдено {verdict[1]}. Перезапуска не было; "
                       "перезагрузите колонку.")
    deadline = time.monotonic() + WAIT_S
    while True:
        lines = activation_lines()
        if last is not None and last in lines:
            idx = len(lines) - 1 - lines[::-1].index(last)
            new = lines[idx + 1:]
        else:
            new = lines
        if all(any(p in line for line in new) for p in paths):
            return True, "Колонка загрузила модель."
        if time.monotonic() >= deadline:
            break
        time.sleep(POLL_S)
    return False, (f"Не дождались загрузки модели за {WAIT_S} с. Перезагрузите колонку и запустите `status`; "
                   "до этого установку считать готовой нельзя.")


def registry_keys(raw, slot):
    """Множество (путь, crc) записей слота. Формат файла не важен: maind может переписать его иначе."""
    try:
        registry = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise SystemExit("spotter.json не читается как JSON")
    models = registry.get("models") if isinstance(registry, dict) else None
    if not isinstance(models, list):
        raise SystemExit("В spotter.json нет списка models")
    return {(entry.get("path"), str(entry.get("crc")))
            for entry in models if isinstance(entry, dict) and entry.get("type") == slot}


def describe_keys(keys):
    return ", ".join(f"путь {path} crc {crc}" for path, crc in sorted(keys, key=str)) or "нет записей"


def finish(slots_info, keys_before, slot, no_restart):
    """Перезапуск (если нужен) и проверка: записи слота не изменились, в слотах наша модель."""
    if no_restart:
        print("Перезапуск не делали (--no-restart): модель подхватится после перезагрузки колонки.")
    else:
        ok_restart, message = restart_platformd([s["path"] for s in slots_info])
        if not ok_restart:
            raise SystemExit(f"{message} Файлы в слотах уже на месте.")
        print(message)
    keys_after = registry_keys(read_registry_bytes(), slot)
    if keys_after != keys_before:
        raise SystemExit(f"Запись слота в spotter.json изменилась во время установки: было "
                         f"{describe_keys(keys_before)}; стало {describe_keys(keys_after)}. Проверьте колонку вручную.")
    for info in slots_info:
        md5 = remote_md5s(info["path"]).get(NNET)
        if md5 != info["md5"]:
            raise SystemExit(
                f"В слоте {info['path']} не наша модель: колонка могла вернуть заводскую. "
                "Перезагрузите колонку и запустите `status`; писать «готово» нельзя.")
        print(f"Слот {info['path']}: наша модель на месте, crc реестра {info['crc']} не менялся.")


def swap_into_slot(slot_path, stage_name):
    """Папка слота → stage/<name>.old, stage/<name> → на место слота. Второе переименование не вышло — возвращаем."""
    slot = remote(slot_path)
    stage = remote(STAGE_DIR + "/" + stage_name)
    old = stage + ".old"
    script = (
        "set -e\n"
        f"rm -rf {q(old)}\n"
        f"mv {q(slot)} {q(old)}\n"
        f"if ! mv {q(stage)} {q(slot)}; then\n"
        f"  mv {q(old)} {q(slot)}\n"
        "  exit 1\n"
        "fi\n"
        f"rm -rf {q(old)}\n"
    )
    try:
        sh_script(script, "Замена папки слота")
    except SystemExit as exc:
        # Говорим «возвращена», только если папка слота на месте; иначе старая папка осталась в stage.
        if remote_exists(slot_path):
            raise SystemExit(f"Замена папки слота {slot_path} не удалась, старая папка возвращена на место. {exc}")
        raise SystemExit(f"Замена папки слота {slot_path} не удалась: папка слота не на месте, старая лежит в "
                         f"{STAGE_DIR}/{stage_name}.old. {exc}")


def install_slot(slot, model_dir, tmp):
    slot_path, crc = slot["path"], slot["crc"]
    key = str(crc)
    current = tmp / "current"
    download(slot_path, current)
    if folder_crc(current) != crc:
        raise SystemExit(f"Папка слота {slot_path} даёт crc {folder_crc(current)}, в реестре {crc}: "
                         "модель уже подменена или колонка считает сумму иначе. Остановлено.")
    backup = f"{BACKUP_DIR}/{key}"
    installed = read_installed()
    if not remote_exists(backup):
        slot_md5 = remote_md5s(slot_path).get(NNET)
        if slot_md5 is not None and installed.get(crc) == slot_md5:
            raise SystemExit(f"В слоте {slot_path} уже стоит наша модель, а бэкапа заводской нет. "
                             "Восстановить заводскую нельзя; остановлено.")
        tmp_backup = backup + ".tmp"
        sh_script(
            "set -e\n"
            f"mkdir -p {q(remote(BACKUP_DIR))}\n"
            f"rm -rf {q(remote(tmp_backup))}\n"
            f"mkdir {q(remote(tmp_backup))}\n"
            f"cp -r {q(remote(slot_path))} {q(remote(tmp_backup + '/model'))}\n"
            f"cp {q(remote(REGISTRY))} {q(remote(tmp_backup + '/spotter.json'))}\n",
            "Создание бэкапа")
        if local_md5s(current) != remote_md5s(tmp_backup + "/model"):
            raise SystemExit("Копия слота на колонке не совпала с исходной; бэкап не создан.")
        sh_script(f"set -e\nmv {q(remote(tmp_backup))} {q(remote(backup))}\n", "Фиксация бэкапа")

    factory = tmp / "factory"
    download(backup + "/model", factory)
    assembled = tmp / "assembled"
    shutil.copytree(factory, assembled)
    for name in REQUIRED:
        shutil.copy2(model_dir / name, assembled / name)
    changed = match(str(assembled), crc)
    if folder_crc(assembled) != crc:
        raise SystemExit("Сборка папки не дала нужный crc.")

    stage_name = key
    stage = STAGE_DIR + "/" + stage_name
    sh_script(f"set -e\nmkdir -p {q(remote(STAGE_DIR))}\nrm -rf {q(remote(stage))}\nmkdir {q(remote(stage))}\n",
              "Подготовка stage")
    upload(assembled, stage)
    if remote_md5s(stage) != local_md5s(assembled):
        raise SystemExit("Файлы на колонке не совпали с локальными после загрузки; слот не тронут.")
    swap_into_slot(slot_path, stage_name)
    md5 = local_md5s(assembled)[NNET]
    installed[crc] = md5
    write_installed(installed)
    return {"path": slot_path, "crc": crc, "md5": md5, "changed": changed}


def install(args):
    model_dir = Path(args.model)
    for name in REQUIRED:
        if not (model_dir / name).is_file():
            raise SystemExit(f"В папке модели нет {name}: {model_dir}")
    slots = read_slots(args.slot)
    keys_before = registry_keys(read_registry_bytes(), args.slot)
    tmp = Path(tempfile.mkdtemp(prefix="station-install-"))
    try:
        done = []
        for slot in slots:
            work = tmp / str(len(done))
            work.mkdir()
            info = install_slot(slot, model_dir, work)
            print(f"Слот {info['path']}: подогнано весов {info['changed']}, crc {info['crc']} сохранён.")
            done.append(info)
        finish(done, keys_before, args.slot, args.no_restart)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def pull(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Папка {out} не пуста: укажите другую --out")
    slots = read_slots(args.slot)
    if args.crc is not None:
        slots = [s for s in slots if s["crc"] == args.crc]
        if not slots:
            raise SystemExit(f"Нет слота с crc {args.crc} в spotter.json")
    crcs = sorted({s["crc"] for s in slots})
    if len(crcs) > 1:
        listing = "\n".join(f"  {s['path']}  crc {s['crc']}" for s in slots)
        raise SystemExit(f"Слотов с разными crc несколько:\n{listing}\nУкажите нужный через --crc.")
    slot = slots[0]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".pull-", dir=out.parent))
    try:
        model = tmp / "model"
        download(slot["path"], model)
        crc = folder_crc(model)
        if crc != slot["crc"]:
            raise SystemExit(f"Папка слота даёт crc {crc}, в реестре {slot['crc']}: модель уже подменена "
                             "или колонка считает сумму иначе. Остановлено.")
        if out.exists():
            out.rmdir()
        os.replace(model, out)
        (out / "crc.txt").write_text(f"{crc}\n", encoding="utf-8")
        print(f"Скачано: {out}, crc {crc} совпадает с реестром.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def model_label(installed_md5, nnet_md5, backup_md5):
    """Подпись модели в слоте. «Заводская» — только при совпадении с бэкапом этого crc."""
    if installed_md5 is None:
        return "без отметки об установке (заводская или поставлена другим способом)"
    if nnet_md5 == installed_md5:
        return "своя модель"
    if backup_md5 is not None and backup_md5 == nnet_md5:
        return "заводская"
    return "не наша и не заводская (md5 не совпал ни с отметкой installed, ни с бэкапом)"


def status(args):
    slots = read_slots(args.slot)
    installed = read_installed()
    tmp = Path(tempfile.mkdtemp(prefix="station-status-"))
    try:
        for index, slot in enumerate(slots):
            folder = tmp / str(index)
            download(slot["path"], folder)
            crc = folder_crc(folder)
            crc_note = "совпадает" if crc == slot["crc"] else f"НЕ совпадает (папка {crc})"
            nnet_md5 = hashlib.md5((folder / NNET).read_bytes()).hexdigest()
            backup_exists = remote_exists(f"{BACKUP_DIR}/{slot['crc']}")
            backup_md5 = None
            if backup_exists:
                backup_md5 = remote_md5s(f"{BACKUP_DIR}/{slot['crc']}/model").get(NNET)
            label = model_label(installed.get(slot["crc"]), nnet_md5, backup_md5)
            print(f"слот {slot['path']}")
            print(f"  crc реестра {slot['crc']}, {crc_note}")
            print(f"  модель: {label}")
            print(f"  бэкап заводской: {'есть' if backup_exists else 'нет'}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    try:
        lines = activation_lines()
        print(f"последняя строка журнала: {lines[-1] if lines else 'нет строк ACTIVATION'}")
    except SystemExit as exc:
        print(f"журнал: {exc}")


def rollback(args):
    slots = read_slots(args.slot)
    targets = [s for s in slots if remote_exists(f"{BACKUP_DIR}/{s['crc']}/model")]
    if not targets:
        raise SystemExit("Бэкапов заводских файлов нет: откатывать нечего.")
    keys_before = registry_keys(read_registry_bytes(), args.slot)
    tmp = Path(tempfile.mkdtemp(prefix="station-rollback-"))
    try:
        done = []
        for slot in targets:
            backup_model = f"{BACKUP_DIR}/{slot['crc']}/model"
            stage_name = str(slot["crc"])
            stage = STAGE_DIR + "/" + stage_name
            sh_script(f"set -e\nmkdir -p {q(remote(STAGE_DIR))}\nrm -rf {q(remote(stage))}\n"
                      f"cp -r {q(remote(backup_model))} {q(remote(stage))}\n", "Подготовка отката")
            if remote_md5s(stage) != remote_md5s(backup_model):
                raise SystemExit("Копия заводских файлов на колонке не совпала с бэкапом; слот не тронут.")
            swap_into_slot(slot["path"], stage_name)
            done.append({"path": slot["path"], "crc": slot["crc"],
                         "md5": remote_md5s(backup_model)[NNET]})
            print(f"Слот {slot['path']}: возвращены заводские файлы.")
        ok(f"rm -f {q(remote(INSTALLED))}", what="Удаление installed")
        finish(done, keys_before, args.slot, args.no_restart)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def build_parser():
    parser = argparse.ArgumentParser(description="Установка своей модели слова в слот споттера Станции Лайт.")
    parser.add_argument("--ssh", default=os.environ.get("STATION_SSH"),
                        help='команда ssh до колонки, например "ssh -p 2222 root@<IP>" (или переменная STATION_SSH)')
    sub = parser.add_subparsers(dest="command", required=True)

    p_pull = sub.add_parser("pull", help="скачать заводскую папку слота")
    p_pull.add_argument("--out", required=True, help="папка назначения (пустая или отсутствующая)")
    p_pull.add_argument("--crc", type=int, help="crc слота, если слотов несколько")
    p_pull.add_argument("--slot", default=DEFAULT_SLOT)
    p_pull.set_defaults(func=pull)

    p_install = sub.add_parser(
        "install", help="поставить свою модель в слот",
        epilog=("Если лампа загорается и сразу гаснет, слово отклоняет облако. "
                "Смотрите раздел «Если облако отклоняет слово» в README."))
    p_install.add_argument("model", help="папка модели: acoustic_model.nnet, flags.txt, words.txt")
    p_install.add_argument("--slot", default=DEFAULT_SLOT)
    p_install.add_argument("--no-restart", action="store_true", help="не перезапускать споттер")
    p_install.set_defaults(func=install)

    p_status = sub.add_parser("status", help="состояние слота, ничего не меняя")
    p_status.add_argument("--slot", default=DEFAULT_SLOT)
    p_status.set_defaults(func=status)

    p_rollback = sub.add_parser("rollback", help="вернуть заводские файлы из бэкапа")
    p_rollback.add_argument("--slot", default=DEFAULT_SLOT)
    p_rollback.add_argument("--no-restart", action="store_true", help="не перезапускать споттер")
    p_rollback.set_defaults(func=rollback)
    return parser


def main(argv=None):
    global SSH
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if not args.ssh:
        raise SystemExit("Укажите --ssh или переменную STATION_SSH.")
    SSH = args.ssh
    args.func(args)


if __name__ == "__main__":
    main()
