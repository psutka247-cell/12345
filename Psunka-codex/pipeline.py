"""Processing pipeline orchestration for Toloka audio fragments."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time

import numpy as np

from classifier import ClassificationResult, classify_fragment
from postprocessing import PostprocessRules, TranscriptPostprocessor
from speaker_detection import SpeakerDetectionResult, SpeakerDetector
import config

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    text: str
    classification: ClassificationResult
    speakers: SpeakerDetectionResult
    processing_seconds: float


def classify_transcript_pipeline(text: str, samples: np.ndarray | None, sample_rate: int, detector: SpeakerDetector | None = None) -> PipelineResult:
    started = time.perf_counter()
    detector = detector or SpeakerDetector()
    speakers = detector.detect(samples, sample_rate)
    if speakers.multi_speaker:
        result = ClassificationResult(3, "multiple or overlapping speakers")
        processed = ""
    else:
        post = TranscriptPostprocessor(PostprocessRules(config.REPLACEMENTS, config.ASR_REPLACEMENTS, config.SPOKEN_NAME_FORMS, config.COLLOQUIAL_REPLACEMENTS, config.YO_WORD_REPLACEMENTS))
        processed = post.process(text)
        result = classify_fragment(processed, samples, sample_rate, speaker_count=speakers.speaker_count, has_overlap=speakers.has_overlap)
    elapsed = time.perf_counter() - started
    LOG.info("Конвейер завершён за %.3f с: категория %s", elapsed, result.category)
    return PipelineResult(processed, result, speakers, elapsed)
