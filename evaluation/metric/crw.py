"""CRW metric and shared StereoCRW network features for prepared stereo audio.

Protocol: 16 kHz, 1024-sample patches at stride 4, 49 patches per 100 ms
window, ResNet9 with 128 outputs, +/-1.5 ms ITD search, temperature 0.05.
FSAD pools the raw left/right network embeddings into 15 temporal bins each.
Network and STFT follow https://github.com/IFICL/stereocrw.

The upstream encoder is MIT licensed:
Copyright (c) 2022 Ziyang Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math
from pathlib import Path

import numpy as np


class CRWMetric:
    """Compare clip-average ITD; share the encoder features with FSAD.

    checkpoint must be the official FreeMusic-StereoCRW-1024.pth.tar, or its
    encoder state dictionary. batch_size counts individual ResNet input patches,
    rather than windows, to keep peak memory bounded.
    """

    sample_rate = 16000
    patch_size = 1024
    patch_stride = 4
    patch_num = 49
    window_samples = 1600
    max_delay_ms = 1.5
    temperature = 0.05
    fsad_bins = 15

    def __init__(self, checkpoint, device="cpu", batch_size=32):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("StereoCRW batch_size must be a positive integer")
        checkpoint = Path(checkpoint).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"StereoCRW checkpoint not found: {checkpoint}. "
                "Use the official FreeMusic-StereoCRW-1024.pth.tar checkpoint."
            )
        try:
            import torch
            from torch import nn
            from torchvision.models.resnet import BasicBlock, ResNet
        except ImportError as error:
            raise RuntimeError("StereoCRW requires torch and torchvision") from error

        self._torch = torch
        self.device = torch.device(device)
        self.batch_size = batch_size
        network = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=128)
        network.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError("StereoCRW checkpoint must contain an encoder state dictionary")
        state = payload.get("state_dict", payload)
        if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
            raise ValueError("StereoCRW state_dict must map parameter names to tensors")
        state = {key.removeprefix("module."): value for key, value in state.items()}
        if any(key.startswith("net.") for key in state):
            # Upstream also saves the STFT window and training-loss state.
            # Only the complete encoder is needed for inference.
            state = {key[4:]: value for key, value in state.items() if key.startswith("net.")}
        try:
            network.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise ValueError(f"StereoCRW checkpoint does not match the required ResNet9 encoder: {checkpoint}") from error
        self.network = network.to(self.device).eval().requires_grad_(False)
        self.stft_window = torch.hann_window(256, device=self.device)

    def _encode_patches(self, patches: np.ndarray) -> np.ndarray:
        torch = self._torch
        features = []
        with torch.inference_mode():
            for start in range(0, len(patches), self.batch_size):
                batch = np.ascontiguousarray(patches[start:start + self.batch_size])
                audio = torch.from_numpy(batch).to(self.device)
                spectrum = torch.stft(
                    audio, n_fft=256, hop_length=8, win_length=256,
                    window=self.stft_window, center=True, pad_mode="reflect",
                    normalized=False, onesided=True, return_complex=True,
                )
                spectrum = torch.view_as_real(spectrum).permute(0, 3, 2, 1)
                spectrum = spectrum[:, :, :-1, :-1].contiguous()
                features.append(self.network(spectrum).cpu().numpy())
        return np.concatenate(features, axis=0)

    def _mean_itd_ms(self, left: np.ndarray, right: np.ndarray) -> float:
        # Each row compares one left patch against nearby right patches.
        left = left / np.maximum(np.linalg.norm(left, axis=-1, keepdims=True), 1e-12)
        right = right / np.maximum(np.linalg.norm(right, axis=-1, keepdims=True), 1e-12)
        affinity = np.matmul(left, right.transpose(0, 2, 1)) / self.temperature
        indices = np.arange(self.patch_num)
        offsets = indices[None, :] - indices[:, None]
        max_offset = int(math.floor(self.sample_rate * self.max_delay_ms / 1000 / self.patch_stride))
        affinity = np.where(np.abs(offsets)[None, :, :] <= max_offset, affinity, -1e20)
        weights = np.exp(affinity - affinity.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        delay_ms = offsets.astype(np.float32) * (1000.0 * self.patch_stride / self.sample_rate)
        itd = np.sum(weights * delay_ms[None, :, :], axis=-1)
        if max_offset > 0 and self.patch_num > 2 * max_offset:
            itd = itd[:, max_offset:-max_offset]
        return float(itd.mean(axis=-1).mean())

    def _pool_embedding(self, features: np.ndarray, bins: int | None = None) -> np.ndarray:
        if bins is None:
            bins = self.fsad_bins
        torch = self._torch
        tensor = torch.from_numpy(features.reshape(-1, features.shape[-1]).T[None])
        pooled = torch.nn.functional.adaptive_avg_pool1d(tensor, bins)
        return pooled[0].T.reshape(-1).numpy()

    def extract(self, stereo: np.ndarray, sample_rate: int, *, extra_fsad_bins=()) -> dict:
        """Extract ITD and pool the same per-ear features for each requested FSAD resolution."""
        stereo = np.asarray(stereo, dtype=np.float32)
        if stereo.ndim != 2 or stereo.shape[1] != 2 or len(stereo) == 0:
            raise ValueError("StereoCRW expects nonempty stereo audio with shape [samples, 2]")
        if not np.isfinite(stereo).all():
            raise ValueError("StereoCRW audio contains NaN or Inf")
        if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
            raise ValueError("StereoCRW sample_rate must be a positive integer")
        if sample_rate != self.sample_rate:
            from scipy.signal import resample_poly
            divisor = math.gcd(int(sample_rate), self.sample_rate)
            stereo = resample_poly(
                stereo, self.sample_rate // divisor, int(sample_rate) // divisor, axis=0,
            ).astype(np.float32)

        audio_length = self.patch_size + self.patch_stride * (self.patch_num - 1)
        center_offset = max(0, (self.window_samples - audio_length) // 2)
        starts = range(0, len(stereo), self.window_samples)
        windows = np.zeros((len(starts), 2, audio_length), dtype=np.float32)
        for index, start in enumerate(starts):
            segment = stereo[start + center_offset:start + center_offset + audio_length]
            windows[index, :, :len(segment)] = segment.T
        patch_indices = self.patch_stride * np.arange(self.patch_num)[:, None] + np.arange(self.patch_size)
        features = []
        for ear in range(2):
            patches = windows[:, ear, :][:, patch_indices]
            encoded = self._encode_patches(patches.reshape(-1, self.patch_size))
            features.append(encoded.reshape(len(windows), self.patch_num, -1))

        result = {"itd_ms": self._mean_itd_ms(features[0], features[1])}
        outputs = {"fsad_feature": self.fsad_bins}
        outputs.update({f"fsad_feature_{bins}": bins for bins in extra_fsad_bins})
        for name, bins in outputs.items():
            embedding = np.concatenate([self._pool_embedding(feature, bins) for feature in features])
            result[name] = embedding.astype(np.float32, copy=False)
        return result

    @staticmethod
    def compute(reference_itd_ms: float, prediction_itd_ms: float) -> float:
        """Squared error between clip means, in unscaled milliseconds squared."""
        reference = float(reference_itd_ms)
        prediction = float(prediction_itd_ms)
        if not math.isfinite(reference) or not math.isfinite(prediction):
            raise ValueError("CRW requires finite ITD estimates in milliseconds")
        return (prediction - reference) ** 2
