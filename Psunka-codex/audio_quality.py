"""Pre-STT audio quality checks for recorded Toloka clips."""
from __future__ import annotations

from dataclasses import dataclass
import logging

import numpy as np

import config
from audio_utils import compute_rms, compute_snr_db, is_too_short, spectral_entropy

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioQualityResult:
    ok: bool
    category: int | None
    reason: str
    rms: float
    snr_db: float
    spectral_entropy: float


def validate_recording_before_stt(samples: np.ndarray | None, sample_rate: int) -> AudioQualityResult:
    """Return category 4 for clips that have no useful signal and must not go to STT."""
    rms = compute_rms(samples)
    snr = compute_snr_db(samples)
    entropy = spectral_entropy(samples)
    if samples is None or samples.size == 0:
        LOG.info("Pre-STT audio rejected: empty recording")
        return AudioQualityResult(False, 4, "empty recording", rms, snr, entropy)
    if is_too_short(samples, sample_rate, config.MIN_RECORDING_SECONDS):
        LOG.info("Pre-STT audio rejected: too short")
        return AudioQualityResult(False, 4, "recording too short", rms, snr, entropy)
    silent = rms <= config.RMS_SILENCE_THRESHOLD
    noise_like = snr <= config.SNR_NOISE_THRESHOLD_DB and entropy >= config.SPECTRAL_ENTROPY_NOISE_THRESHOLD
    tone_like_noise = snr <= config.SNR_NOISE_THRESHOLD_DB and entropy <= config.SPECTRAL_ENTROPY_TONE_THRESHOLD
    if silent or noise_like or tone_like_noise:
        LOG.info("Pre-STT audio rejected: no useful signal rms=%.6f snr=%.2f entropy=%.3f", rms, snr, entropy)
        return AudioQualityResult(False, 4, "silence/noise without useful speech", rms, snr, entropy)
    return AudioQualityResult(True, None, "ok", rms, snr, entropy)
