"""Log-power spectral distance without the factor 10 used for dB."""

import numpy as np
from scipy.signal import stft


class LSDMetric:
    def __init__(self, n_fft=2048, hop_length=512):
        if not 0 < hop_length <= n_fft:
            raise ValueError("Require 0 < hop_length <= n_fft")
        self.n_fft = n_fft
        self.hop_length = hop_length

    def _log_power(self, audio):
        _, _, spectrum = stft(
            audio, window="hann", nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length, nfft=self.n_fft,
            axis=0, boundary=None, padded=False,
        )
        return np.log10(np.maximum(np.abs(spectrum) ** 2, 1e-16))

    def compute(self, reference, prediction) -> float:
        """Matching [samples, channels] arrays at the same rate and time origin."""
        ref, pred = np.asarray(reference), np.asarray(prediction)
        if ref.ndim != 2 or ref.shape != pred.shape or min(ref.shape) == 0:
            raise ValueError("LSD inputs must have the same nonempty [samples, channels] shape")
        if not np.isfinite(ref).all() or not np.isfinite(pred).all():
            raise ValueError("LSD inputs contain NaN or Inf")
        if len(ref) < self.n_fft:
            pad = ((0, self.n_fft - len(ref)), (0, 0))
            ref, pred = np.pad(ref, pad), np.pad(pred, pad)
        squared = (self._log_power(ref) - self._log_power(pred)) ** 2
        return float(np.sqrt(np.mean(squared, axis=0)).mean())
