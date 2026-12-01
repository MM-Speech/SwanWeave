"""FSAD from the network embeddings returned by CRWMetric.extract.

This shares the CRW encoder and measures its embedding distributions; it does
not fit a distribution to ITD sequences or introduce another metric.
"""

from evaluation.metric.fd import frechet_distance


class FSADMetric:
    """Unscaled Frechet distance between clip-level network embeddings."""

    @staticmethod
    def compute(reference_features, prediction_features) -> float:
        return frechet_distance(reference_features, prediction_features)
