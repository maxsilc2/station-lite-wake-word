"""Прямой проход модели активации на numpy и постобработка chen14.

CLI:  python tools/forward.py <папка модели> file.wav [file.wav ...] [--gain 32]
В папке модели нужны acoustic_model.nnet и flags.txt.

Фронтенд: log-mel fbank Kaldi (torchaudio), 40 бинов, окно 25 мс, сдвиг 10 мс, dither 0.
Окно свёрток каузальное, шаг 1: текущий кадр — последний отвод окна.
Вход умножается на --gain и обрезается до [-1, 1]: канал vqe_0 колонки очень тихий, поэтому по умолчанию 32.
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnet3_reader import read_nnet  # noqa: E402

FBANK_KW = dict(num_mel_bins=40, frame_length=25.0, frame_shift=10.0, dither=0.0,
                energy_floor=0.0, sample_frequency=16000)
FRAME_S = 0.01


def read_flags(path):
    flags = {}
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split(" ", 1)
        if len(parts) == 2:
            flags[parts[0]] = parts[1].strip()
        elif parts and parts[0]:
            flags[parts[0]] = ""
    return flags


def load_wav16k(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"{path}: частота {sr} Гц, нужно 16000 Гц")
    return x


def fbank(wav):
    import torch
    import torchaudio
    x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0)
    f = torchaudio.compliance.kaldi.fbank(x, **FBANK_KW)
    return f.numpy().astype(np.float32)  # T x 40


def gconv(x, W, bias, S):
    # Отводы окна: смещения -(K-1)..0, пустые кадры в начале — нули.
    T, Cn = x.shape
    K = W.shape[1]
    xp = np.pad(x, ((K - 1, 0), (0, 0)))
    Wf = W.astype(np.float32) * S
    out = np.zeros((T, Cn), dtype=np.float32)
    for j in range(K):
        out += xp[j:j + T, :] * Wf[:, j][None, :]
    return out + bias[None, :]


def forward_net(net, feats):
    x = feats.astype(np.float32)
    first = True
    for node, c in net["ordered"]:
        p = c.params
        t = c.type
        if t == "FixedBiasComponent":
            # cmvn: первый сдвиг вычитается, остальные прибавляются
            if first:
                x = x - p["Bias"][None, :]
            else:
                x = x + p["Bias"][None, :]
            first = False
        elif t == "FixedScaleComponent":
            x = x * p["Scales"][None, :]
        elif t == "Q16FixedAffineComponent":
            W = p["LinearParams"].astype(np.float32) * p["S"]
            x = x @ W.T + p["BiasParams"][None, :]
        elif t == "Q16GroupConvCorouComponent":
            x = gconv(x, p["LinearParams"], p["BiasParams"], p["S"])
        elif t == "RectifiedLinearComponent":
            x = np.maximum(x, 0.0)
        elif t == "SoftmaxComponent":
            z = x - x.max(axis=1, keepdims=True)
            e = np.exp(z)
            x = e / e.sum(axis=1, keepdims=True)
        else:
            raise ValueError(f"нет реализации для {t}")
    return x  # T x n_classes (softmax)


def chen14_scores(probs, w_smooth, w_max, idx):
    """Chen, Parada, Heigold 2014: сглаживание по w_smooth кадрам, затем максимум
    в скользящем окне w_max кадров, заканчивающемся текущим кадром."""
    p = probs[:, idx].astype(np.float64)
    if w_smooth > 1:
        k = np.ones(w_smooth) / w_smooth
        p = np.convolve(p, k, mode="same")
    scores = np.zeros(len(p))
    for t in range(len(p)):
        lo = max(0, t - w_max + 1)
        scores[t] = p[lo:t + 1].max()
    return scores


def max_confidence(net, feats, flags):
    """Возвращает (максимум уверенности, номер кадра пика)."""
    probs = forward_net(net, feats)
    sc = chen14_scores(probs, int(flags.get("w-smooth", 1)), int(flags.get("w-max", 60)), 1)
    return float(sc.max()), int(np.argmax(sc))


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Прогон wav-файлов через модель: максимум уверенности и срабатывание.")
    ap.add_argument("model_dir", help="папка модели с acoustic_model.nnet и flags.txt")
    ap.add_argument("wav", nargs="+")
    ap.add_argument("--gain", type=float, default=32.0, help="усиление входа: канал vqe_0 очень тихий (по умолчанию 32)")
    a = ap.parse_args()
    for name in ("acoustic_model.nnet", "flags.txt"):
        if not os.path.isfile(os.path.join(a.model_dir, name)):
            raise SystemExit(f"В папке модели нет {name}: {a.model_dir}")
    flags = read_flags(os.path.join(a.model_dir, "flags.txt"))
    thr = float(flags["thresholds"].split(":")[0])
    net = read_nnet(os.path.join(a.model_dir, "acoustic_model.nnet"))
    for w in a.wav:
        wav = load_wav16k(w)
        if a.gain != 1.0:
            wav = np.clip(wav * a.gain, -1.0, 1.0).astype(np.float32)
        conf, peak = max_confidence(net, fbank(wav), flags)
        verdict = "СРАБОТАЛО" if conf >= thr else "-"
        print(f"{os.path.basename(w):<32} максимум={conf:.4f}  пик={peak * FRAME_S:.2f} с  {verdict}")


if __name__ == "__main__":
    main()
