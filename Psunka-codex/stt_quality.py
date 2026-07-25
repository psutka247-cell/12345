"""Quality gate for STT results before text classification."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import re

import numpy as np

import config
from audio_utils import compute_rms, is_too_short

LOG = logging.getLogger(__name__)
WORD_RE = re.compile(r"[а-яёa-z]{2,}", re.IGNORECASE)
LETTER_RE = re.compile(r"[а-яёa-z]", re.IGNORECASE)
PUNCT_ONLY_RE = re.compile(r"^[\W_\d]+$", re.UNICODE)


@dataclass(frozen=True)
class STTQualityResult:
    ok: bool
    reason: str


def validate_stt_result(text: str | None, *, confidence: float | None = None, samples: np.ndarray | None = None, sample_rate: int = config.OUT_RATE) -> STTQualityResult:
    """Return false when STT output is too weak and category 3 must be used immediately."""
    value = (text or "").strip()
    if samples is not None:
        if is_too_short(samples, sample_rate, config.MIN_RECORDING_SECONDS):
            LOG.info("STT quality rejected: recording too short")
            return STTQualityResult(False, "recording too short")
        if compute_rms(samples) <= config.RMS_SILENCE_THRESHOLD:
            LOG.info("STT quality rejected: silent/noise recording")
            return STTQualityResult(False, "silent or noise-only recording")
    if confidence is not None and confidence < config.STT_MIN_CONFIDENCE:
        LOG.info("STT quality rejected: low confidence %.3f", confidence)
        return STTQualityResult(False, "low confidence")
    if not value:
        return STTQualityResult(False, "empty stt text")
    if len(value) <= config.STT_MIN_TEXT_CHARS:
        return STTQualityResult(False, "too few characters")
    if PUNCT_ONLY_RE.fullmatch(value):
        return STTQualityResult(False, "punctuation or garbage only")
    letters = LETTER_RE.findall(value)
    if len(letters) <= config.STT_MIN_LETTERS:
        return STTQualityResult(False, "too few letters")
    words = WORD_RE.findall(value)
    if len(words) < config.STT_MIN_WORDS:
        return STTQualityResult(False, "too few normal words")
    if all(word.lower() in config.FRAGMENT_MARKERS for word in words):
        return STTQualityResult(False, "fragment markers only")
    short_words = sum(1 for word in words if len(word) <= 2)
    if short_words == len(words) and len(words) <= config.STT_MIN_WORDS:
        return STTQualityResult(False, "ambiguous short words")
    return STTQualityResult(True, "ok")
