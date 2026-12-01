"""Paired AudioSet KL(target || prediction), using CNN14 sigmoid outputs."""
import numpy as np


class KLMetric:
    """Categorical KL on row-normalized AudioSet class scores."""

    @staticmethod
    def compute(ref_features, pred_features) -> np.ndarray:
        """Return one KL per matched clip; average these for a dataset score.

        Each nonnegative class-score vector is clipped at 1e-8 then normalized to
        sum one. This is categorical KL on normalized multi-label scores, not
        Bernoulli KL and not KL between dataset-mean class histograms.
        """
        reference = np.asarray(ref_features, dtype=np.float64)
        prediction = np.asarray(pred_features, dtype=np.float64)
        if reference.ndim != 2 or prediction.shape != reference.shape or not len(reference):
            raise ValueError("KL needs equally shaped nonempty [clips, classes] arrays")
        if reference.shape[1] < 1:
            raise ValueError("KL needs at least one class")
        for values in (reference, prediction):
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError("KL class scores must be finite and nonnegative")
            if np.any(values.sum(axis=1) <= 0):
                raise ValueError("KL class-score rows must have positive mass")
        reference = np.maximum(reference, 1e-8)
        prediction = np.maximum(prediction, 1e-8)
        reference /= reference.sum(axis=1, keepdims=True)
        prediction /= prediction.sum(axis=1, keepdims=True)
        return np.sum(reference * (np.log(reference) - np.log(prediction)), axis=1)
