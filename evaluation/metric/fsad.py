"""FSAD from pooled left/right StereoCRW network embeddings."""

from evaluation.metric.fd import frechet_distance


class FSADMetric:
    """Frechet distance between clip-level embeddings, multiplied by 10."""

    scale = 10.0

    @staticmethod
    def compute(reference_features, prediction_features) -> float:
        return FSADMetric.scale * frechet_distance(reference_features, prediction_features)
