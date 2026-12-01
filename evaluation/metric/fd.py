# PANNs network adapted from audioset_tagging_cnn.
# Copyright (c) 2018-2020 Qiuqiang Kong
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""PANNs FD on raw 2048-D CNN14 clip embeddings.

The local official checkpoint supplies the frozen STFT and mel filterbank.
Power-to-dB preprocessing follows PANNs; old evaluator values using a different
frontend are not interchangeable. Model weights are loaded lazily, offline.
"""
from pathlib import Path
import math
from numbers import Integral
from typing import Sequence

import numpy as np

def frechet_distance(reference, prediction) -> float:
    """Distance between Gaussians fitted with unbiased sample covariances.

    At least two observations per distribution are required. A single example
    cannot estimate a covariance, so it must not silently become a mean distance.
    Use the smaller sample-space SVD when embeddings exceed the sample count.
    """
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    if ref.ndim != 2 or pred.ndim != 2 or ref.shape[1] != pred.shape[1] or ref.shape[1] == 0:
        raise ValueError("Features must be 2D matrices with the same nonzero dimension")
    if min(len(ref), len(pred)) < 2:
        raise ValueError("Fréchet distance requires at least two observations on each side")
    if not np.isfinite(ref).all() or not np.isfinite(pred).all():
        raise ValueError("Features contain NaN or Inf")
    mean_ref, mean_pred = ref.mean(axis=0), pred.mean(axis=0)
    a = (ref - mean_ref) / np.sqrt(len(ref) - 1)
    b = (pred - mean_pred) / np.sqrt(len(pred) - 1)
    mean_term = float(np.sum((mean_ref - mean_pred) ** 2))
    trace_ref, trace_pred = float(np.sum(a * a)), float(np.sum(b * b))
    if ref.shape[1] > max(len(ref), len(pred)):
        cross_trace = float(np.linalg.svd(a @ b.T, compute_uv=False).sum())
    else:
        cov_ref, cov_pred = a.T @ a, b.T @ b
        eigenvalues, eigenvectors = np.linalg.eigh(cov_ref)
        sqrt_ref = (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))) @ eigenvectors.T
        middle = sqrt_ref @ cov_pred @ sqrt_ref
        cross_trace = float(np.sqrt(np.maximum(np.linalg.eigvalsh((middle + middle.T) / 2), 0)).sum())
    distance = mean_term + trace_ref + trace_pred - 2 * cross_trace
    tolerance = 1e-7 * max(1.0, mean_term + trace_ref + trace_pred)
    if distance < -tolerance:
        raise ArithmeticError(f"Numerically invalid Fréchet distance: {distance}")
    return float(max(0.0, distance))


AudioInput = tuple[np.ndarray, int]


def resample_mono(audio: AudioInput, target_rate: int) -> np.ndarray:
    """Validate mono floating-point PCM and resample without peak normalization."""
    waveform, sample_rate = audio
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("Expected a nonempty mono waveform [samples]")
    if not np.isfinite(waveform).all():
        raise ValueError("Audio contains non-finite samples")
    if not isinstance(sample_rate, Integral) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if not isinstance(target_rate, Integral) or target_rate <= 0:
        raise ValueError("target_rate must be a positive integer")
    if sample_rate != target_rate:
        from scipy.signal import resample_poly

        divisor = math.gcd(int(sample_rate), int(target_rate))
        waveform = resample_poly(
            waveform, int(target_rate) // divisor, int(sample_rate) // divisor
        ).astype(np.float32)
    return np.ascontiguousarray(waveform)


def _load_state(path):
    import torch

    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Metric checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a tensor state dictionary: {path}")
    for wrapper in ("model", "state_dict"):
        if wrapper in payload:
            payload = payload[wrapper]
            break
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid state dictionary: {path}")
    return {key.removeprefix("module."): value for key, value in payload.items()}


def _make_panns(state):
    import torch
    from torch import nn
    from torch.nn import functional as F

    frontend_keys = (
        "spectrogram_extractor.stft.conv_real.weight",
        "spectrogram_extractor.stft.conv_imag.weight",
        "logmel_extractor.melW",
    )
    missing = [key for key in frontend_keys if key not in state]
    if missing:
        raise ValueError(
            "Use the full official Cnn14_mAP=0.431.pth checkpoint; "
            f"missing frontend tensors: {missing}"
        )
    real, imag, mel = (state[key].float() for key in frontend_keys)
    if (tuple(real.shape) != (513, 1, 1024) or imag.shape != real.shape
            or tuple(mel.shape) != (513, 64)):
        raise ValueError("Checkpoint is not the expected 32 kHz/64-mel PANNs CNN14")

    class ConvBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            for index, source in ((1, in_channels), (2, out_channels)):
                setattr(self, f"conv{index}", nn.Conv2d(
                    source, out_channels, 3, padding=1, bias=False))
                setattr(self, f"bn{index}", nn.BatchNorm2d(out_channels))

        def forward(self, x, pool_size):
            for index in (1, 2):
                x = F.relu_(getattr(self, f"bn{index}")(
                    getattr(self, f"conv{index}")(x)))
            return F.avg_pool2d(x, pool_size)

    class Cnn14(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("_real", real, persistent=False)
            self.register_buffer("_imag", imag, persistent=False)
            self.register_buffer("_mel", mel, persistent=False)
            self.bn0 = nn.BatchNorm2d(64)
            channels = (1, 64, 128, 256, 512, 1024, 2048)
            for index in range(1, 7):
                setattr(self, f"conv_block{index}", ConvBlock(
                    channels[index - 1], channels[index]))
            self.fc1 = nn.Linear(2048, 2048)
            self.fc_audioset = nn.Linear(2048, 527)

        def forward(self, waveform):
            # Use the frozen official STFT/mel tensors, not a replacement mel
            # filterbank. Log power is in dB, reference 1, without top-dB clipping.
            padded = F.pad(waveform[:, None], (512, 512), mode="reflect")
            power = (F.conv1d(padded, self._real, stride=320).square()
                     + F.conv1d(padded, self._imag, stride=320).square())
            mel_power = power.transpose(1, 2) @ self._mel
            x = (10.0 * torch.log10(mel_power.clamp_min(1e-10)))[:, None]
            x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
            for index in range(1, 7):
                x = getattr(self, f"conv_block{index}")(
                    x, (2, 2) if index < 6 else (1, 1))
            x = x.mean(dim=3)
            x = x.amax(dim=2) + x.mean(dim=2)
            embedding = F.relu_(self.fc1(x))
            return embedding, torch.sigmoid(self.fc_audioset(embedding))

    model = Cnn14()
    core = {key: value for key, value in state.items()
            if not key.startswith(("spectrogram_extractor.", "logmel_extractor."))}
    model.load_state_dict(core, strict=True)
    return model


class FDMetric:
    """CNN14 clip embeddings and sigmoid AudioSet probabilities.

    All clips are encoded separately, so neither their duration nor their
    features depend on another clip's batch padding. Clips shorter than one
    second are zero-padded to one second to support all pooling stages.
    """

    def __init__(self, weights_path, device="cpu"):
        self.weights_path = Path(weights_path)
        self.device = str(device)
        self._model = None

    def _load(self):
        if self._model is None:
            self._model = _make_panns(_load_state(self.weights_path))
            self._model = self._model.to(self.device).eval().requires_grad_(False)
        return self._model

    def extract(self, audios: Sequence[AudioInput]):
        import torch

        if not len(audios):
            raise ValueError("PANNs needs at least one audio clip")
        model = self._load()
        embeddings, probabilities = [], []
        with torch.inference_mode():
            for audio in audios:
                waveform = resample_mono(audio, 32000)
                if waveform.size < 32000:
                    waveform = np.pad(waveform, (0, 32000 - waveform.size))
                embedding, probability = model(
                    torch.from_numpy(waveform[None]).to(self.device))
                embeddings.append(embedding[0].cpu().numpy())
                probabilities.append(probability[0].cpu().numpy())
        return np.stack(embeddings), np.stack(probabilities)

    @staticmethod
    def compute(ref_features, pred_features) -> float:
        """Compare dataset distributions of raw 2048-D clip embeddings."""
        return frechet_distance(ref_features, pred_features)
