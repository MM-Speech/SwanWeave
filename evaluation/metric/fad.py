# Network adapted from torchvggish: Copyright 2020 Harri Taylor.
# Frontend adapted from VGGish: Copyright 2017 The TensorFlow Authors.
# Modified for lazy local loading and per-clip unquantized features.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""VGGish FAD on unquantized, post-ReLU 128-D patch embeddings.

Concatenate every clip's patches before compute(); longer clips contribute
more patches. No PCA or quantization. The released FC weights require NHWC
flattening, correcting the old evaluator's different feature convention.
"""
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from evaluation.metric.fd import AudioInput, _load_state, frechet_distance, resample_mono


@lru_cache(maxsize=1)
def _vggish_mel_matrix():
    # HTK triangular bands on magnitude spectra, without Slaney area scaling.
    frequencies = np.linspace(0.0, 8000.0, 257)
    mel = 1127.0 * np.log1p(frequencies / 700.0)
    edges = np.linspace(1127.0 * np.log1p(125.0 / 700.0),
                        1127.0 * np.log1p(7500.0 / 700.0), 66)
    lower = (mel[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    upper = (edges[2:] - mel[:, None]) / (edges[2:] - edges[1:-1])
    weights = np.maximum(0.0, np.minimum(lower, upper))
    weights[0] = 0.0
    weights.setflags(write=False)
    return weights


def vggish_patches(audio: AudioInput) -> np.ndarray:
    """Nonoverlapping patches of 96 10-ms log-mel frames, 64 bands.

    Use 25-ms periodic-Hann windows, 512-point magnitude FFT, HTK mel bands
    125--7500 Hz, log(mel + 0.01). No STFT centering, PCA or quantization.
    A clip too short for one complete patch is padded in waveform space;
    otherwise incomplete trailing frames/patches are dropped as upstream does.
    """
    waveform = resample_mono(audio, 16000)
    minimum = 400 + 95 * 160
    if waveform.size < minimum:
        waveform = np.pad(waveform, (0, minimum - waveform.size))
    frames = np.lib.stride_tricks.sliding_window_view(waveform, 400)[::160]
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400) / 400)
    magnitude = np.abs(np.fft.rfft(frames * window, n=512, axis=1))
    logmel = np.log(magnitude @ _vggish_mel_matrix() + 0.01)
    patch_count = logmel.shape[0] // 96
    return logmel[:patch_count * 96].reshape(patch_count, 96, 64).astype(np.float32)


def _make_vggish(state):
    from torch import nn

    class Vggish(nn.Module):
        def __init__(self):
            super().__init__()
            layers, in_channels = [], 1
            for value in (64, "pool", 128, "pool", 256, 256,
                          "pool", 512, 512, "pool"):
                if value == "pool":
                    layers.append(nn.MaxPool2d(2, 2))
                else:
                    layers.extend((nn.Conv2d(in_channels, value, 3, padding=1),
                                   nn.ReLU(inplace=True)))
                    in_channels = value
            self.features = nn.Sequential(*layers)
            self.embeddings = nn.Sequential(
                nn.Linear(512 * 6 * 4, 4096), nn.ReLU(inplace=True),
                nn.Linear(4096, 4096), nn.ReLU(inplace=True),
                nn.Linear(4096, 128), nn.ReLU(inplace=True))

        def forward(self, x):
            x = self.features(x)
            # The released torchvggish FC weights expect TensorFlow NHWC order.
            return self.embeddings(x.permute(0, 2, 3, 1).contiguous().flatten(1))

    model = Vggish()
    model.load_state_dict(state, strict=True)
    return model


class FADMetric:
    """Unquantized, post-ReLU VGGish 128-D patch embeddings; no PCA."""

    def __init__(self, weights_path, device="cpu", batch_size=64):
        self.weights_path = Path(weights_path)
        self.device = str(device)
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("VGGish batch_size must be positive")
        self._model = None

    def _load(self):
        if self._model is None:
            self._model = _make_vggish(_load_state(self.weights_path))
            self._model = self._model.to(self.device).eval().requires_grad_(False)
        return self._model

    def extract(self, audios: Sequence[AudioInput]) -> list[np.ndarray]:
        import torch

        if not len(audios):
            raise ValueError("VGGish needs at least one audio clip")
        model = self._load()
        result = []
        with torch.inference_mode():
            for audio in audios:
                patches = vggish_patches(audio)
                chunks = []
                for start in range(0, len(patches), self.batch_size):
                    inputs = torch.from_numpy(patches[start:start + self.batch_size, None])
                    chunks.append(model(inputs.to(self.device)).cpu().numpy())
                result.append(np.concatenate(chunks, axis=0))
        return result

    @staticmethod
    def compute(ref_features, pred_features) -> float:
        """Compare two concatenated patch matrices [patches, 128]."""
        return frechet_distance(ref_features, pred_features)
