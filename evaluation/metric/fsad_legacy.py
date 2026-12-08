"""FSAD with the historical W/Y horizontal FOA fold-down."""

import numpy as np

from evaluation.metric.fsad import FSADMetric


class FSADLegacyMetric(FSADMetric):
    """Use the same raw 2560-D features and unscaled distance as FSAD."""

    @staticmethod
    def decode(audio: np.ndarray) -> np.ndarray:
        """Convert WYZX FOA with the old decoder; native stereo passes through."""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 2 or audio.shape[1] not in (2, 4) or len(audio) == 0:
            raise ValueError("Legacy FSAD expects nonempty WYZX FOA or L/R stereo")
        if not np.isfinite(audio).all():
            raise ValueError("Legacy FSAD audio contains NaN or Inf")
        if audio.shape[1] == 2:
            return audio

        center = np.sqrt(2.0) * audio[:, 0]
        side = 0.7 * audio[:, 1]
        stereo = np.column_stack((center + side, center - side))
        peak = float(np.max(np.abs(stereo)))
        if peak > 0.99:
            stereo *= 0.99 / peak
        return stereo.astype(np.float32, copy=False)
