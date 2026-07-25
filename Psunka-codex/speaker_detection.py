"""Speaker-count and overlap detection using optional pyannote.audio pipeline."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import tempfile
import wave

import numpy as np

import config
from audio_utils import float32_to_int16_bytes

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpeakerDetectionResult:
    speaker_count: int
    has_overlap: bool = False
    reason: str = "not_run"

    @property
    def multi_speaker(self) -> bool:
        return self.speaker_count >= 2 or self.has_overlap


class SpeakerDetector:
    """Lazy wrapper around pyannote.audio with safe fallback when unavailable."""

    def __init__(self, model_name: str = config.PYANNOTE_PIPELINE, auth_token: str | None = config.PYANNOTE_AUTH_TOKEN):
        self.model_name = model_name
        self.auth_token = auth_token
        self._pipeline = None

    def available(self) -> bool:
        return bool(config.ENABLE_SPEAKER_DETECTION)

    def detect(self, samples: np.ndarray | None, sample_rate: int) -> SpeakerDetectionResult:
        LOG.info("Запуск определения говорящих")
        if samples is None or samples.size == 0:
            return SpeakerDetectionResult(0, False, "empty_audio")
        if not self.available():
            LOG.info("Speaker Detection отключён")
            return SpeakerDetectionResult(1, False, "disabled")
        try:
            pipeline = self._get_pipeline()
            with _temp_wav(samples, sample_rate) as path:
                diarization = pipeline(path)
            speakers = {speaker for _, _, speaker in diarization.itertracks(yield_label=True)}
            overlap = _has_overlap([(turn.start, turn.end) for turn, _, _ in diarization.itertracks(yield_label=True)])
            result = SpeakerDetectionResult(len(speakers), overlap, "pyannote")
            LOG.info("Говорящих: %s, перекрытие: %s", result.speaker_count, result.has_overlap)
            return result
        except Exception as exc:
            LOG.warning("Speaker Detection недоступен: %r", exc)
            return SpeakerDetectionResult(1, False, "fallback_single_speaker")

    def _get_pipeline(self):
        if self._pipeline is None:
            from pyannote.audio import Pipeline
            self._pipeline = Pipeline.from_pretrained(self.model_name, use_auth_token=self.auth_token)
        return self._pipeline


class _temp_wav:
    def __init__(self, samples: np.ndarray, sample_rate: int):
        self.samples = samples
        self.sample_rate = sample_rate
        self.name = ""
    def __enter__(self) -> str:
        fd, self.name = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with wave.open(self.name, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self.sample_rate)
            wf.writeframes(float32_to_int16_bytes(self.samples))
        return self.name
    def __exit__(self, *_) -> None:
        try: os.unlink(self.name)
        except OSError: pass


def _has_overlap(segments: list[tuple[float, float]]) -> bool:
    ordered = sorted(segments)
    return any(start < prev_end for (_, prev_end), (start, _) in zip(ordered, ordered[1:]))
