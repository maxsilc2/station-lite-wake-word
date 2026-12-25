"""Сборка готовой папки модели: экспорт best.pt в acoustic_model.nnet, новый порог и сверка чисел.

python tools/build_model.py --base work/base --run work/run --out work/model [--threshold X]

Из --base берутся acoustic_model.nnet, flags.txt, words.txt. В flags.txt меняется только строка
thresholds; слово в flags.txt и words.txt не меняется, поэтому в журнале колонки останется «яндекс».
"""
import argparse
import csv
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forward as reference  # noqa: E402
import tnet as tn  # noqa: E402
from nnet3_reader import component_spans, read_nnet  # noqa: E402

VERIFY_CLIPS = 50
MAX_DELTA = 1e-3


def quantize(weights):
    if not np.isfinite(weights).all():
        raise ValueError("Нечисловые веса")
    peak = np.max(np.abs(weights))
    scale = np.float32(float(peak) / 32767) if peak else np.float32(1)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Неверный масштаб Q16")
    ints = np.rint(weights.astype(np.float64) / float(scale))
    return scale, np.clip(ints, -32768, 32767).astype("<i2")


def audit_full_export(original, actual, model, weights, expected, changed):
    """Проверка каждого обученного параметра против float-чекпойнта."""
    assert changed == expected, {"missing": sorted(set(expected) - set(changed)),
                                 "unexpected": sorted(set(changed) - set(expected))}
    source = {comp.name: comp for comp in original["components"]}
    decoded = {comp.name: comp for comp in actual["components"]}
    audit = []
    for (_, before), (kind, op) in zip(original["ordered"], model.ops, strict=True):
        comp = decoded[before.name]
        row = {"name": comp.name, "type": comp.type, "replaced": comp.name in expected,
               "fields": [], "max_weight_error": None}
        if row["replaced"] and kind in {"affine", "gconv"}:
            w = weights[f"params_.{op['idx_w']}"].numpy()
            b = weights[f"params_.{op['idx_b']}"].numpy()
            ints = comp.params["LinearParams"]
            scale = np.float32(comp.params["S"])
            assert scale > 0 and ints.min() >= -32768 and ints.max() <= 32767
            assert np.array_equal(comp.params["BiasParams"], b), comp.name
            err = float(np.max(np.abs(ints.astype(np.float32) * scale - w)))
            tolerance = 0.5 * float(scale) + 2 * np.finfo(np.float32).eps * np.max(np.abs(w))
            assert err <= tolerance, (comp.name, err, tolerance)
            row.update(fields=["S", "LinearParams", "BiasParams"], max_weight_error=err,
                       q16_scale=float(scale), max_weight_error_limit=float(tolerance))
        elif row["replaced"]:
            key = {"bias": "Bias", "scale": "Scales"}[kind]
            vec = weights[f"params_.{op['idx']}"].numpy()
            scale, ints = quantize(vec)
            reconstructed = ints.astype(np.float32) * scale
            assert np.array_equal(comp.params[key], reconstructed), comp.name
            err = float(np.max(np.abs(reconstructed - vec)))
            tolerance = 0.5 * float(scale) + 2 * np.finfo(np.float32).eps * np.max(np.abs(vec))
            assert err <= tolerance, (comp.name, err, tolerance)
            row.update(fields=[key], max_weight_error=err, q16_scale=float(scale),
                       max_weight_error_limit=float(tolerance), q16_reconstructed_as_fv=True)
        else:
            assert all(np.array_equal(comp.params[k], value)
                       for k, value in source[comp.name].params.items()), comp.name
        audit.append(row)
    assert len(audit) == len(decoded)
    return audit


def export(base, checkpoint, output, quantized_checkpoint, config):
    """Пишет acoustic_model.nnet: меняются только обученные payload, остальные байты — как в base.
    Возвращает список изменённых компонент."""
    original = read_nnet(base)
    model = tn.TNet.from_nnet(base)
    pretrained = {key: value.clone() for key, value in model.state_dict().items()}
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    original_bytes = base.read_bytes()
    patched = bytearray(original_bytes)
    spans = component_spans(original_bytes, original["components"])
    changed = []
    patch_ranges = []
    quantized = model.state_dict()
    for (_, comp), (kind, op) in zip(original["ordered"], model.ops, strict=True):
        keys = [k for k in ("idx_w", "idx_b", "idx") if k in op]
        keys = [f"params_.{op[k]}" for k in keys]
        if all(torch.equal(weights[k], pretrained[k]) for k in keys):
            continue
        payloads = spans[comp.name][2]
        if kind in {"affine", "gconv"}:
            weight, bias = [weights[k].numpy() for k in keys]
            if not np.isfinite(bias).all():
                raise ValueError(f"{comp.name}: нечисловое смещение")
            scale, ints = quantize(weight)
            quantized[keys[0]] = torch.from_numpy(ints.astype(np.float32) * scale)
            fields = {"S": struct.pack("<f", scale), "LinearParams": ints.tobytes(),
                      "BiasParams": bias.astype("<f4").tobytes()}
        elif kind in {"bias", "scale"}:
            vec = weights[keys[0]].numpy()
            if not np.isfinite(vec).all():
                raise ValueError(f"{comp.name}: нечисловые данные")
            if config is not None:
                # Эти компоненты хранятся как FV: веса кладутся на сетку Q16,
                # в файл пишутся точные восстановленные float.
                scale, ints = quantize(vec)
                vec = ints.astype(np.float32) * scale
                quantized[keys[0]] = torch.from_numpy(vec)
            fields = {"Bias" if kind == "bias" else "Scales": vec.astype("<f4").tobytes()}
        else:
            raise ValueError(f"Нельзя менять {comp.name} ({kind})")
        for key, data in fields.items():
            offset = payloads[key]
            patched[offset:offset + len(data)] = data
            patch_ranges.append((offset, offset + len(data)))
        changed.append(comp.name)

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_bytes(patched)
    actual = read_nnet(tmp)
    assert actual["graph"] == original["graph"]
    assert len(patched) == len(original_bytes)
    assert component_spans(patched, actual["components"]) == spans
    structure = lambda net: [(c.name, c.type, [(k, np.shape(v)) for k, v in c.params.items()])
                             for c in net["components"]]
    assert structure(actual) == structure(original)
    assert [name for name, (lo, hi, _) in spans.items() if patched[lo:hi] != original_bytes[lo:hi]] == sorted(
        changed, key=lambda name: spans[name][0])
    cursor = 0
    for lo, hi in sorted(patch_ranges):
        assert lo >= cursor and patched[cursor:lo] == original_bytes[cursor:lo]
        cursor = hi
    assert patched[cursor:] == original_bytes[cursor:]
    from_file = tn.TNet.from_nnet(tmp).state_dict()
    assert all(torch.equal(from_file[k], v) for k, v in quantized.items())
    audit = None
    if config is not None:
        expected = json.loads(config.read_text(encoding="utf-8"))["trainable_components"]
        audit = audit_full_export(original, actual, model, weights, expected, changed)
    tmp.replace(output)
    torch.save(quantized, quantized_checkpoint)
    if audit is not None:
        # отчёт по компонентам — в папку результата обучения, не в папку модели
        audit_path = config.parent / "nnet3_component_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(f"Отчёт по компонентам: {audit_path}", flush=True)
    print(f"Проверки экспорта пройдены: граф и структура совпадают, байты вне payload не менялись, "
          f"изменено компонент: {len(changed)} из {len(spans)}", flush=True)
    return changed


def verify_numeric(rows, base, numpy_nnet, q16_checkpoint, flags_path):
    """NumPy по новому файлу против torch с квантованными весами на клипах из val.csv."""
    torch.set_num_threads(1)
    flags = tn.read_flags(flags_path)
    numpy_net = read_nnet(numpy_nnet)
    q16 = tn.TNet.from_nnet(base).cpu().eval()
    q16.load_state_dict(torch.load(q16_checkpoint, map_location="cpu", weights_only=True))
    worst, worst_path = 0.0, None
    for row in rows:
        wav = np.clip(tn.load_wav16k(row["path"]) * 32, -1, 1).astype(np.float32)
        feat = reference.fbank(wav)
        conf_numpy, _ = reference.max_confidence(numpy_net, feat, flags)
        with torch.no_grad():
            conf_torch = float(tn.chen14_torch(q16(torch.from_numpy(feat)), 1, 60)[0])
        delta = abs(conf_numpy - conf_torch)
        if delta > worst:
            worst, worst_path = delta, row["path"]
    return worst, worst_path, len(rows)


NO_THRESHOLD_TEXT = ("Модель не различает слово и речь: порог не найден. Нужны ещё записи или эпохи. "
                     "Если порог известен, задайте его явно: --threshold (число от 0 до 1, не включая 1)")


def choose_threshold(val_threshold, explicit):
    """Порог для flags.txt. Явный --threshold принимается только в (0, 1); val_threshold ≥ 1 — отказ."""
    if explicit is not None:
        if not 0 < explicit < 1:
            raise SystemExit(f"--threshold должен быть в интервале (0, 1), задано: {explicit}")
        return explicit
    if val_threshold >= 1:
        raise SystemExit(NO_THRESHOLD_TEXT)
    return val_threshold


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Сборка папки модели из результата обучения.")
    ap.add_argument("--base", type=Path, required=True, help="папка с заводской моделью")
    ap.add_argument("--run", type=Path, required=True, help="папка результата обучения")
    ap.add_argument("--out", type=Path, required=True, help="папка готовой модели")
    ap.add_argument("--threshold", type=float, default=None,
                    help="порог для flags.txt от 0 до 1, не включая 1 (по умолчанию val_threshold из best.json)")
    a = ap.parse_args()
    for name in ("acoustic_model.nnet", "flags.txt", "words.txt"):
        if not (a.base / name).is_file():
            raise SystemExit(f"В папке заводской модели нет {name}: {a.base}")
    for name in ("best.pt", "best.json", "config.json", "val.csv"):
        if not (a.run / name).is_file():
            raise SystemExit(f"В папке результата нет {name}: {a.run}")

    best = json.loads((a.run / "best.json").read_text(encoding="utf-8"))
    thr = choose_threshold(best["val_threshold"], a.threshold)
    thr_text = f"{round(float(thr), 6):g}"
    a.out.mkdir(parents=True, exist_ok=True)
    base_nnet = a.base / "acoustic_model.nnet"
    out_nnet = a.out / "acoustic_model.nnet"
    q16_checkpoint = a.run / "quantized.pt"
    changed = export(base_nnet, a.run / "best.pt", out_nnet, q16_checkpoint, a.run / "config.json")

    # newline="" — окончания строк остаются как в заводском файле, меняется только thresholds
    with (a.base / "flags.txt").open(encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    replaced = 0
    for index, line in enumerate(lines):
        if line.startswith("thresholds "):
            ending = line[len(line.rstrip("\r\n")):]
            lines[index] = f"thresholds {thr_text}{ending}"
            replaced += 1
    if replaced != 1:
        raise SystemExit(f"В flags.txt должна быть одна строка thresholds, найдено: {replaced}")
    with (a.out / "flags.txt").open("w", encoding="utf-8", newline="") as handle:
        handle.writelines(lines)
    shutil.copyfile(a.base / "words.txt", a.out / "words.txt")

    size = os.path.getsize(out_nnet)
    print(f"порог: {thr_text}; размер acoustic_model.nnet: {size} байт; изменено компонент: {len(changed)}",
          flush=True)

    with (a.run / "val.csv").open(encoding="utf-8", newline="") as handle:
        val_rows = list(csv.DictReader(handle))
    picks = np.linspace(0, len(val_rows) - 1, min(VERIFY_CLIPS, len(val_rows))).astype(int)
    worst, worst_path, count = verify_numeric([val_rows[i] for i in picks], base_nnet, out_nnet,
                                              q16_checkpoint, a.base / "flags.txt")
    print(f"сверка NumPy и torch Q16: клипов {count}, максимум расхождения {worst:.3g} ({worst_path})",
          flush=True)
    if worst >= MAX_DELTA:
        raise SystemExit(f"Расхождение NumPy и torch {worst:.3g} не меньше {MAX_DELTA:g}: модель не собрана")


if __name__ == "__main__":
    main()
