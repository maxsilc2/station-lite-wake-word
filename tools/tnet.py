"""Прямой проход модели активации на torch (GPU, дифференцируемый).

Тот же порядок вычислений, что в forward.py: окно свёрток каузальное, шаг 1.
Веса читаются через nnet3_reader.read_nnet; на torch переходят как float32, W = LinearParams * S.

  from tnet import TNet, load_wav16k, fbank_feats, chen14_torch, read_flags
  net = TNet.from_nnet("acoustic_model.nnet").to("cuda").eval()
  probs = net.forward_probs(fbank_feats(wav).to("cuda"))      # T x n_classes (softmax)
  conf, peak_t, scores = chen14_torch(probs, w_smooth, w_max, idx=1)

Порядок параметров в params_ не менять: от него зависят чекпойнты.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnet3_reader import read_nnet  # noqa: E402

torch.set_float32_matmul_precision("highest")  # без TF32: сверка с numpy в float32

FBANK_KW = dict(num_mel_bins=40, frame_length=25.0, frame_shift=10.0, dither=0.0,
                energy_floor=0.0, sample_frequency=16000)


def load_wav16k(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"{path}: частота {sr} Гц, нужно 16000 Гц")
    return x


def fbank_feats(wav_np):
    """Тот же фронтенд, что forward.fbank: torchaudio kaldi fbank, сигнал float в [-1, 1]."""
    import torchaudio
    x = torch.as_tensor(np.ascontiguousarray(wav_np, dtype=np.float32)).unsqueeze(0)
    return torchaudio.compliance.kaldi.fbank(x, **FBANK_KW)  # T x 40, float32


class TNet(nn.Module):
    def __init__(self, ops):
        super().__init__()
        self.ops = ops          # list of (kind, payload); payload: dict с параметрами
        self.params_ = nn.ParameterList()
        for kind, pl in ops:
            if kind in ("bias", "fixed_bias_first", "scale"):
                pl["idx"] = len(self.params_)
                self.params_.append(nn.Parameter(torch.as_tensor(pl["vec"]), requires_grad=True))
            elif kind == "affine":
                pl["idx_w"] = len(self.params_)
                self.params_.append(nn.Parameter(torch.as_tensor(pl["W"]), requires_grad=True))
                pl["idx_b"] = len(self.params_)
                self.params_.append(nn.Parameter(torch.as_tensor(pl["b"]), requires_grad=True))
            elif kind == "gconv":
                pl["idx_w"] = len(self.params_)
                self.params_.append(nn.Parameter(torch.as_tensor(pl["W"]), requires_grad=True))
                pl["idx_b"] = len(self.params_)
                self.params_.append(nn.Parameter(torch.as_tensor(pl["b"]), requires_grad=True))
                K = pl["W"].shape[1]
                # отводы окна: -(K-1)..0 (каузальное окно, шаг 1)
                pl["offs"] = torch.as_tensor(np.arange(K) - (K - 1))

    @classmethod
    def from_nnet(cls, path):
        net = read_nnet(path)
        ops = []
        first = True
        for node, c in net["ordered"]:
            p = c.params
            t = c.type
            if t == "FixedBiasComponent":
                kind = "fixed_bias_first" if first else "bias"
                ops.append((kind, {"vec": p["Bias"].astype(np.float32)}))
                first = False
            elif t == "FixedScaleComponent":
                ops.append(("scale", {"vec": p["Scales"].astype(np.float32)}))
            elif t == "Q16FixedAffineComponent":
                W = (p["LinearParams"].astype(np.float32) * np.float32(p["S"]))
                ops.append(("affine", {"W": W, "b": p["BiasParams"].astype(np.float32)}))
            elif t == "Q16GroupConvCorouComponent":
                W = (p["LinearParams"].astype(np.float32) * np.float32(p["S"]))
                ops.append(("gconv", {"W": W, "b": p["BiasParams"].astype(np.float32)}))
            elif t == "RectifiedLinearComponent":
                ops.append(("relu", {}))
            elif t == "SoftmaxComponent":
                ops.append(("softmax", {}))
            else:
                raise ValueError(f"нет реализации для {t}")
        m = cls(ops)
        last_affine = [pl for kind, pl in ops if kind == "affine"][-1]
        m.n_classes = int(last_affine["W"].shape[0])  # выходной слой: 2 класса (filler, слово)
        m.input_dim = net["graph"]["input_dim"]
        return m

    def forward_probs(self, feats):
        """feats: T x 40 (на том же устройстве, что модель). Возвращает T x n_classes (softmax)."""
        x = feats
        for kind, pl in self.ops:
            if kind == "fixed_bias_first":
                x = x - self.params_[pl["idx"]][None, :]
            elif kind == "bias":
                x = x + self.params_[pl["idx"]][None, :]
            elif kind == "scale":
                x = x * self.params_[pl["idx"]][None, :]
            elif kind == "affine":
                x = x @ self.params_[pl["idx_w"]].T + self.params_[pl["idx_b"]][None, :]
            elif kind == "gconv":
                x = self._gconv(x, pl)
            elif kind == "relu":
                x = torch.clamp(x, min=0.0)
            elif kind == "softmax":
                x = torch.softmax(x, dim=1)
        return x

    def _gconv(self, x, pl):
        T, C = x.shape
        W = self.params_[pl["idx_w"]]  # C x K
        b = self.params_[pl["idx_b"]]
        offs = pl["offs"].to(x.device)
        L = int(max(0, -int(offs.min())))
        R = int(max(0, int(offs.max())))
        xp = F.pad(x, (0, 0, L, R))  # (T+L+R) x C
        idx = torch.arange(T, device=x.device)[:, None] + L + offs[None, :]  # T x K
        g = xp[idx]  # T x K x C
        out = torch.einsum("tkc,ck->tc", g, W)
        return out + b[None, :]

    def forward(self, feats):
        return self.forward_probs(feats)


def chen14_torch(probs, w_smooth, w_max, idx=1):
    """Как forward.chen14_scores. Возвращает (максимум: скаляр, номер кадра пика, все значения по кадрам)."""
    p = probs[:, idx]
    if w_smooth > 1:
        k = torch.ones(w_smooth, device=p.device, dtype=p.dtype) / w_smooth
        # numpy.convolve(mode='same'): длина сохраняется, центрирование как у numpy
        p = F.conv1d(F.pad(p[None, None, :], (w_smooth // 2, w_smooth - 1 - w_smooth // 2)), k[None, None, :])[0, 0]
    padded = F.pad(p[None, None, :], (w_max - 1, 0), value=float("-inf"))
    sc = F.max_pool1d(padded, kernel_size=w_max, stride=1)[0, 0]  # T: максимум в окне, заканчивающемся кадром
    peak_t = int(torch.argmax(sc).item())
    return sc.max(), peak_t, sc


def read_flags(path):
    flags = {}
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split(" ", 1)
        if len(parts) == 2:
            flags[parts[0]] = parts[1].strip()
        elif parts and parts[0]:
            flags[parts[0]] = ""
    return flags
