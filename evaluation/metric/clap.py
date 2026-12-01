"""LAION CLAP text-to-audio cosine, loaded only from a local HF model folder."""
from pathlib import Path
from typing import Sequence

import numpy as np

from evaluation.metric.fd import AudioInput, resample_mono


class CLAPMetric:
    """Score matched captions and mono clips with laion/larger_clap_general.

    The caller supplies FOA W or a stereo-to-mono signal. Long clips use a
    deterministic center crop to the processor's maximum duration
    (normally 10 seconds). Short-clip padding uses the saved CLAP processor.
    Only the unfused model protocol is supported; fusion models are rejected.
    No network downloads, PCA or score-by-100 rescaling are performed.
    """

    def __init__(self, model_dir, device="cpu", batch_size=6):
        self.model_dir = Path(model_dir).expanduser()
        self.device = str(device)
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("CLAP batch_size must be positive")
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is None:
            if not self.model_dir.is_dir():
                raise FileNotFoundError(f"Local CLAP model directory not found: {self.model_dir}")
            from transformers import ClapModel, ClapProcessor

            self._processor = ClapProcessor.from_pretrained(
                self.model_dir, local_files_only=True)
            model = ClapModel.from_pretrained(
                self.model_dir, local_files_only=True)
            if bool(getattr(model.config.audio_config, "enable_fusion", False)):
                raise ValueError(
                    "Use unfused laion/larger_clap_general for this CLAP protocol; "
                    "fusion models introduce a different preprocessing protocol")
            self._model = model.to(self.device).eval().requires_grad_(False)
        return self._model, self._processor

    def compute(self, captions: Sequence[str], audios: Sequence[AudioInput]) -> np.ndarray:
        """Return the cosine for each matched caption/audio pair."""
        audio_features, text_features = self._embed(captions, audios)
        return (audio_features * text_features).sum(dim=-1).cpu().numpy().astype(np.float64)

    def compute_group(self, captions: Sequence[str], audios: Sequence[AudioInput]) -> np.ndarray:
        """Score three candidate audios against the same three captions.

        Encode each audio and caption once. Each output is that candidate's
        mean cosine over all three text embeddings, with equal text weights.
        """
        if len(captions) != 3 or len(audios) != 3:
            raise ValueError("Grouped CLAP needs exactly three captions and three candidate audios")
        audio_features, text_features = self._embed(captions, audios)
        return (audio_features @ text_features.T).mean(dim=1).cpu().numpy().astype(np.float64)

    def _embed(self, captions: Sequence[str], audios: Sequence[AudioInput]):
        import torch

        if not len(audios) or len(captions) != len(audios):
            raise ValueError("CLAP needs equally sized nonempty captions and audio lists")
        if any(not isinstance(text, str) or not text.strip() for text in captions):
            raise ValueError("CLAP captions must be nonempty strings")
        model, processor = self._load()
        sample_rate = int(processor.feature_extractor.sampling_rate)
        max_samples = int(getattr(processor.feature_extractor, "nb_max_samples", sample_rate * 10))
        audio_batches, text_batches = [], []
        with torch.inference_mode():
            for start in range(0, len(audios), self.batch_size):
                waveforms = []
                for audio in audios[start:start + self.batch_size]:
                    waveform = resample_mono(audio, sample_rate)
                    if len(waveform) > max_samples:
                        offset = (len(waveform) - max_samples) // 2
                        waveform = waveform[offset:offset + max_samples]
                    waveforms.append(waveform)
                audio_inputs = processor.feature_extractor(
                    waveforms, sampling_rate=sample_rate, return_tensors="pt",
                    truncation="rand_trunc")
                # We already center-cropped every waveform to max_samples, so
                # rand_trunc never enters its random long-clip crop branch.
                # Do not use fusion: HF may randomly mark one short clip longer.
                text_inputs = processor.tokenizer(
                    list(captions[start:start + self.batch_size]),
                    padding=True, truncation=True, return_tensors="pt")
                audio_inputs = {key: value.to(self.device) for key, value in audio_inputs.items()}
                text_inputs = {key: value.to(self.device) for key, value in text_inputs.items()}
                audio_features = model.get_audio_features(**audio_inputs, return_dict=True)
                text_features = model.get_text_features(**text_inputs, return_dict=True)
                # Transformers 4.x returns tensors; newer releases expose the
                # projected features as ModelOutput.pooler_output.
                audio_features = getattr(audio_features, "pooler_output", audio_features)
                text_features = getattr(text_features, "pooler_output", text_features)
                audio_features = torch.nn.functional.normalize(audio_features.float(), dim=-1)
                text_features = torch.nn.functional.normalize(text_features.float(), dim=-1)
                audio_batches.append(audio_features)
                text_batches.append(text_features)
        return torch.cat(audio_batches), torch.cat(text_batches)
