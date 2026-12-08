"""Left/right GCC-PHAT profile MSE, multiplied by 1e4."""

import numpy as np


class GCCMetric:
    def __init__(self, max_tau_ms=3.0):
        if not np.isfinite(max_tau_ms) or max_tau_ms < 0:
            raise ValueError("max_tau_ms must be finite and nonnegative")
        self.max_tau_ms = max_tau_ms

    def profile(self, stereo, sample_rate):
        audio = np.asarray(stereo, dtype=np.float64)
        if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) == 0:
            raise ValueError("GCC requires nonempty [samples, 2] stereo")
        if not np.isfinite(audio).all() or sample_rate <= 0:
            raise ValueError("GCC requires finite audio and a positive sample rate")
        n_fft = 1 << (2 * len(audio) - 2).bit_length()
        spectrum = np.fft.rfft(audio, n=n_fft, axis=0)
        cross = spectrum[:, 0] * spectrum[:, 1].conj()
        cross /= np.maximum(np.abs(cross), 1e-8)
        correlation = np.fft.irfft(cross, n=n_fft)
        shift = min(int(round(self.max_tau_ms * sample_rate / 1000)), (n_fft - 1) // 2)
        profile = (np.concatenate((correlation[-shift:], correlation[:shift+1]))
                   if shift else correlation[:1])
        return profile / max(float(np.linalg.norm(profile)), 1e-8)

    def compute(self, reference, prediction, sample_rate) -> float:
        if np.shape(reference) != np.shape(prediction):
            raise ValueError("GCC inputs must have matching sample counts and two channels")
        ref = self.profile(reference, sample_rate)
        pred = self.profile(prediction, sample_rate)
        return float(np.mean((ref - pred) ** 2) * 1e4)


class GCCLegacyMetric(GCCMetric):
    """May stereo GCC: original lag bounds and additive-epsilon normalization."""

    def profile(self, stereo, sample_rate):
        audio = np.asarray(stereo)
        if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) == 0:
            raise ValueError("GCC requires nonempty [samples, 2] stereo")
        if not np.isfinite(audio).all() or sample_rate <= 0:
            raise ValueError("GCC requires finite audio and a positive sample rate")
        n_fft = 1 << (2 * len(audio) - 2).bit_length()
        left = np.fft.rfft(audio[:, 0], n=n_fft)
        right = np.fft.rfft(audio[:, 1], n=n_fft)
        cross = left * right.conj()
        cross /= np.maximum(np.abs(cross), 1e-8)
        correlation = np.fft.irfft(cross, n=n_fft)
        shift = min(int(round(float(self.max_tau_ms) * 1e-3 * int(sample_rate))), n_fft // 2)
        profile = np.concatenate((correlation[-shift:], correlation[:shift + 1]))
        return profile / (np.linalg.norm(profile) + 1e-8)
