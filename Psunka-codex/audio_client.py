"""Audio producer and network client loop."""
from __future__ import annotations

import asyncio
import io
import json
import wave
import logging
from collections import deque

import aiohttp
import numpy as np
import sounddevice as sd
import websockets

import config
from audio_quality import validate_recording_before_stt
from audio_utils import AudioFragmentStore, compute_rms, float32_to_int16_bytes, resample_audio, stereo_to_mono
from automation import press_category
from classifier import ClassificationResult
from speaker_detection import SpeakerDetector

LOG = logging.getLogger(__name__)
SPEAKER_DETECTOR = SpeakerDetector()
from consumer import consumer


def list_devices() -> None:
    print("Available audio devices:")
    for index, dev in enumerate(sd.query_devices()):
        print(f"{index}: {dev['name']} (max_in:{dev['max_input_channels']}, max_out:{dev['max_output_channels']}, default_sr:{dev.get('default_samplerate')})")


def choose_device(device_index):
    if device_index is not None:
        return device_index
    hints = ("cable", "vb-audio", "stereo mix", "loopback", "virtual")
    for index, dev in enumerate(sd.query_devices()):
        if any(hint in dev["name"].lower() for hint in hints):
            print(f"Auto-selected device {index}: {dev['name']}")
            return index
    print("No matching virtual cable found; using default input device")
    return None


async def post_combined_via_rest(pcm_bytes: bytes, sample_rate: int, semaphore: asyncio.Semaphore, log=print, session: aiohttp.ClientSession | None = None) -> None:
    async with semaphore:
        with io.BytesIO() as wav_io:
            with wave.open(wav_io, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_bytes)
            data = wav_io.getvalue()
        if session is None:
            timeout = aiohttp.ClientTimeout(total=300)
            async with aiohttp.ClientSession(timeout=timeout) as owned_session:
                await _post_rest_payload(owned_session, data, log)
            return
        await _post_rest_payload(session, data, log)


async def _post_rest_payload(session: aiohttp.ClientSession, data: bytes, log=print) -> None:
    form = aiohttp.FormData()
    form.add_field("file", data, filename="combined.wav", content_type="audio/wav")
    async with session.post(config.REST_URI, data=form) as resp:
        log(f"REST upload status: {resp.status}, response: {await resp.text()}")


async def producer(ws, device_index, audio_store: AudioFragmentStore, recording_event=None, gui_queue=None, log=print, rest_session: aiohttp.ClientSession | None = None) -> None:
    """Record exactly while Toloka is in PLAY and send the whole recording at PAUSE."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=config.AUDIO_QUEUE_MAX_CHUNKS)
    chosen = choose_device(device_index)
    use_rate = config.IN_RATE
    if chosen is not None:
        try:
            use_rate = int(sd.query_devices(chosen).get("default_samplerate", config.IN_RATE))
        except Exception:
            use_rate = config.IN_RATE

    def callback(indata, frames, time_info, status):
        if status:
            log("sounddevice status: " + str(status))
        if q.full():
            LOG.warning("Audio queue full: dropping chunk for backpressure")
            return
        loop.call_soon_threadsafe(q.put_nowait, indata.copy())

    stream = sd.InputStream(device=chosen, samplerate=use_rate, channels=config.IN_CHANNELS, dtype="float32", callback=callback)
    semaphore = asyncio.Semaphore(config.UPLOAD_CONCURRENCY)
    preroll: deque[np.ndarray] = deque()
    preroll_samples = int(config.OUT_RATE * config.AUDIO_PREROLL_SECONDS)
    preroll_length = 0
    recording = False
    recording_chunks: list[np.ndarray] = []
    stream.start()
    LOG.info("Аудиозахват запущен; ожидание PLAY без фиксированного таймера")
    try:
        while True:
            mono = stereo_to_mono(await q.get())
            resampled = resample_audio(mono, use_rate, config.OUT_RATE)
            if recording_event is not None and recording_event.is_set():
                if not recording:
                    recording = True
                    recording_chunks = list(preroll)
                    LOG.info("Старт записи по PLAY, pre-roll chunks=%s", len(recording_chunks))
                recording_chunks.append(resampled)
                continue
            if recording:
                recording = False
                if resampled.size:
                    recording_chunks.append(resampled)
                await _send_recording(recording_chunks, ws, audio_store, semaphore, gui_queue, log, rest_session)
                recording_chunks = []
                preroll.clear()
                preroll_length = 0
                continue
            preroll.append(resampled)
            preroll_length += resampled.size
            while preroll_length > preroll_samples and preroll:
                removed = preroll.popleft()
                preroll_length -= removed.size
    finally:
        stream.stop(); stream.close()


async def _send_recording(chunks: list[np.ndarray], ws, audio_store: AudioFragmentStore, semaphore: asyncio.Semaphore, gui_queue=None, log=print, rest_session: aiohttp.ClientSession | None = None) -> None:
    if not chunks:
        LOG.info("Пустая запись после PAUSE не отправлена")
        return
    recording = np.concatenate(chunks).astype(np.float32)
    audio_store.add(recording, config.OUT_RATE)
    duration = recording.size / float(config.OUT_RATE)
    LOG.info("Завершена запись %.3f с; pre-STT анализ", duration)
    quality = validate_recording_before_stt(recording, config.OUT_RATE)
    if not quality.ok:
        _emit_direct_category(gui_queue, quality.category or 4, quality.reason, quality)
        return
    speakers = SPEAKER_DETECTOR.detect(recording, config.OUT_RATE)
    if speakers.speaker_count <= 0:
        _emit_direct_category(gui_queue, 4, "no speakers detected", quality)
        return
    if speakers.multi_speaker:
        _emit_direct_category(gui_queue, 3, "multiple or overlapping speakers", quality, speakers.speaker_count)
        return
    if config.PROCESS_ONLY_ON_VOICE and compute_rms(recording) <= config.RMS_SILENCE_THRESHOLD:
        LOG.info("Запись пропущена VAD как тишина/шум")
        _emit_direct_category(gui_queue, 4, "vad silence", quality)
        return
    LOG.info("Pre-STT проверка пройдена; отправка в GigaSTT")
    pcm = float32_to_int16_bytes(recording)
    for offset in range(0, len(pcm), config.SERVER_MAX_PAYLOAD):
        await ws.send(pcm[offset : offset + config.SERVER_MAX_PAYLOAD])
    if config.COMBINE_COUNT:
        asyncio.create_task(post_combined_via_rest(pcm, config.OUT_RATE, semaphore, log, rest_session))



def _emit_direct_category(gui_queue, category: int, reason: str, quality, speakers="—") -> None:
    LOG.info("Категория %s без GigaSTT: %s", category, reason)
    press_category(category, press_enter=True, focus_title=config.SITE_WINDOW_TITLE)
    if gui_queue is None:
        return
    result = ClassificationResult(category, reason, quality.rms, quality.snr_db, quality.spectral_entropy)
    try:
        gui_queue.put_nowait(("<<noise>>" if category == 4 else "<<unintelligible speech>>", result, {"speakers": speakers, "processing_seconds": 0.0}))
    except Exception:
        LOG.warning("GUI queue full while emitting direct category")

def _peek_samples(chunks: list[np.ndarray], sample_count: int) -> np.ndarray:
    if sample_count <= 0:
        return np.array([], dtype=np.float32)
    parts: list[np.ndarray] = []
    remaining = sample_count
    for chunk in chunks:
        if remaining <= 0:
            break
        take = min(remaining, chunk.size)
        parts.append(chunk[:take])
        remaining -= take
    if not parts:
        return np.array([], dtype=np.float32)
    return np.concatenate(parts).astype(np.float32)


async def client_loop(device_index, gui_queue, audio_store: AudioFragmentStore, recording_event=None, log=LOG.info) -> None:
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(timeout=timeout) as rest_session:
        while True:
            try:
                log("Подключение к GigaSTT WebSocket")
                async with websockets.connect(config.WS_URI, max_size=None, ping_interval=10, ping_timeout=config.WS_WATCHDOG_TIMEOUT_SECONDS) as ws:
                    await ws.send(json.dumps({"type": "start", "sample_rate": config.OUT_RATE, "channels": config.OUT_CHANNELS, "format": "pcm16"}))
                    await asyncio.gather(producer(ws, device_index, audio_store, recording_event, gui_queue, log, rest_session), consumer(ws, gui_queue, audio_store, log))
            except Exception as exc:
                LOG.error("Ошибка сети GigaSTT: %r", exc)
                log("Reconnect GigaSTT after error: " + repr(exc))
                await asyncio.sleep(config.RETRY_DELAY)
