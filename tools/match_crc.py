"""Подгонка crc папки модели под эталон колонки.

crc папки = CRC32 (zlib) по склейке всех файлов папки в порядке сортировки относительных путей.
Меняем младшие биты весов int16 в acoustic_model.nnet: CRC32 линейна над GF(2), поэтому
переворот бита веса даёт фиксированную добавку к итоговой сумме, и систему из 32 уравнений
решаем методом Гаусса. Размер файла не меняется.

Запуск: python tools/match_crc.py <папка> <crc>
"""
import os
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnet3_reader import component_spans, read_nnet  # noqa: E402

NNET = "acoustic_model.nnet"
WEIGHTS_PER_TRY = 64
RETRIES = 16


def _files(path):
    """Файлы папки в порядке, в котором их склеивает crc: по относительным путям через «/»."""
    root = Path(path)
    rels = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    return [(rel, root / rel) for rel in rels]


def folder_crc(path):
    crc = 0
    for _, full in _files(path):
        with full.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                crc = zlib.crc32(chunk, crc)
    return crc


def _spread(size, count, shift):
    """count индексов по матрице размера size, равномерно; shift сдвигает набор для повторной попытки."""
    if size <= count:
        return list(range(size))
    picks = np.linspace(0, size - 1, count).astype(np.int64)
    return sorted({int((p + shift) % size) for p in picks})


def _solve(columns, need):
    """Набор столбцов над GF(2), сумма которых равна need, либо None (ранг < 32 или need вне пространства)."""
    basis = {}
    for i, col in enumerate(columns):
        vec, mask = col, 1 << i
        for bit in range(31, -1, -1):
            if not (vec >> bit) & 1:
                continue
            if bit in basis:
                vec ^= basis[bit][0]
                mask ^= basis[bit][1]
            else:
                basis[bit] = (vec, mask)
                break
    if len(basis) < 32:
        return None
    vec, mask = need, 0
    for bit in range(31, -1, -1):
        if (vec >> bit) & 1:
            vec ^= basis[bit][0]
            mask ^= basis[bit][1]
    if vec:
        return None
    return [i for i in range(len(columns)) if (mask >> i) & 1]


def match(path, target):
    """Меняет младшие биты весов в acoustic_model.nnet так, чтобы folder_crc(path) стал target.

    Возвращает число изменённых весов. Исходный файл не портится: проверка до записи, запись через временный файл,
    после замены — повторный пересчёт с диска; не сошлось — файл возвращается к исходным байтам.
    """
    root = Path(path)
    files = _files(path)
    rels = [rel for rel, _ in files]
    if NNET not in rels:
        raise ValueError(f"В папке нет {NNET}")
    nnet_path = root / NNET
    original = nnet_path.read_bytes()
    net = read_nnet(nnet_path)
    spans = component_spans(original, net["components"])

    mats = []
    for comp in net["components"]:
        if "LinearParams" in comp.params:
            mats.append((comp.params["LinearParams"].size, spans[comp.name][2]["LinearParams"]))
    if not mats:
        raise ValueError("В модели нет слоёв LinearParams")
    size, payload = max(mats)

    sizes = [full.stat().st_size for _, full in files]
    nnet_offset = sum(s for rel, s in zip(rels, sizes) if rel < NNET)
    total = sum(sizes)
    zero_crc = zlib.crc32(bytes(total))
    current = folder_crc(path)
    need = (target ^ current) & 0xFFFFFFFF
    if need == 0:
        return 0

    chosen = None
    for attempt in range(RETRIES):
        idx = _spread(size, WEIGHTS_PER_TRY, attempt * 7)
        byte_pos = [nnet_offset + payload + 2 * k for k in idx]
        probe = bytearray(total)
        columns = []
        for pos in byte_pos:
            probe[pos] = 1
            columns.append((zlib.crc32(probe) ^ zero_crc) & 0xFFFFFFFF)
            probe[pos] = 0
        picked = _solve(columns, need)
        if picked is not None:
            chosen = [byte_pos[i] for i in picked]
            break
    if chosen is None:
        raise RuntimeError("Не удалось подобрать веса: ранг системы меньше 32 на всех наборах")

    patched = bytearray(original)
    for pos in chosen:
        patched[pos] ^= 1

    tmp = nnet_path.with_name(NNET + ".tmp")
    try:
        tmp.write_bytes(bytes(patched))
        read_nnet(tmp)
        os.replace(tmp, nnet_path)
    finally:
        if tmp.exists():
            tmp.unlink()

    read_nnet(nnet_path)
    if folder_crc(path) != target:
        tmp.write_bytes(original)
        os.replace(tmp, nnet_path)
        raise RuntimeError("После записи сумма с диска не совпала; исходный файл возвращён")
    return len(chosen)


def main(argv):
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    if len(argv) != 2:
        raise SystemExit("Использование: python tools/match_crc.py <папка> <crc>")
    folder, crc_text = argv
    if not crc_text.isdigit() or int(crc_text) > 0xFFFFFFFF:
        raise SystemExit("crc — беззнаковое 32-битное число")
    if not Path(folder, NNET).is_file():
        raise SystemExit(f"В папке нет {NNET}: {folder}")
    try:
        changed = match(folder, int(crc_text))
    except (AssertionError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Не удалось подогнать crc: {exc}")
    print(f"изменено весов: {changed}")
    print(f"crc папки: {folder_crc(folder)}")


if __name__ == "__main__":
    main(sys.argv[1:])
