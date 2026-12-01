"""Decode user audio entirely in memory and prepare deterministic mono PCM."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from math import gcd
import wave

import numpy as np
from scipy.signal import resample_poly
try:
    import soundfile as sf
except ImportError:  # PCM WAV remains usable with the base installation.
    sf = None


class AudioValidationError(ValueError):
    """A user-supplied recording cannot be safely processed."""


@dataclass(frozen=True)
class AudioData:
    samples: np.ndarray
    sample_rate: int
    duration_seconds: float
    original_sample_rate: int

    def to_wav(self) -> bytes:
        buffer = BytesIO()
        with wave.open(buffer, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(self.sample_rate)
            output.writeframes((np.clip(self.samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        return buffer.getvalue()


def _validate_metadata(rate: int, channels: int, frames: int, max_seconds: float) -> float:
    if not 8000 <= rate <= 192000 or not 1 <= channels <= 8:
        raise AudioValidationError("Use audio with 1–8 channels and a sample rate between 8 and 192 kHz.")
    duration = frames / rate
    if duration < 0.15:
        raise AudioValidationError("Record at least 0.15 seconds of audio.")
    if duration > max_seconds:
        raise AudioValidationError(f"Recording is too long. Use a clip of {max_seconds:g} seconds or less.")
    if frames * channels > 24_000_000:
        raise AudioValidationError("Decoded recording is too large. Convert to mono WAV first.")
    return duration


def _read_pcm_wave(payload: bytes, max_seconds: float) -> tuple[np.ndarray, int, int, float]:
    """Portable WAV decoder; optional soundfile extends this to compressed formats."""
    with wave.open(BytesIO(payload), "rb") as source:
        rate, channels, frames = source.getframerate(), source.getnchannels(), source.getnframes()
        duration = _validate_metadata(rate, channels, frames, max_seconds)
        width = source.getsampwidth()
        if width not in {1, 2, 3, 4}:
            raise AudioValidationError("Unsupported WAV sample format. Convert the recording to PCM16 WAV.")
        raw = source.readframes(frames)
        if len(raw) != frames * channels * width:
            raise AudioValidationError("Recording contains invalid or truncated audio samples.")
    if width == 1:
        values = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        values = ((values ^ 0x800000) - 0x800000).astype(np.float32) / 8388608
    else:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648
    return values.reshape(-1, channels), rate, frames, duration


def decode_audio(
    payload: bytes,
    *,
    max_bytes: int = 20 * 1024 * 1024,
    max_seconds: float = 60.0,
    target_sample_rate: int = 16000,
) -> AudioData:
    """Inspect before allocating decoded samples; reject compressed duration bombs."""
    if not payload:
        raise AudioValidationError("The recording is empty. Upload or record some audio first.")
    if len(payload) > max_bytes:
        raise AudioValidationError(f"Recording exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")
    try:
        if sf is None:
            samples, rate, frames, duration = _read_pcm_wave(payload, max_seconds)
        else:
            with sf.SoundFile(BytesIO(payload)) as source:
                rate, channels, frames = source.samplerate, source.channels, len(source)
                duration = _validate_metadata(rate, channels, frames, max_seconds)
                samples = source.read(dtype="float32", always_2d=True)
    except AudioValidationError:
        raise
    except Exception as exc:
        message = "Audio could not be decoded. Try a PCM WAV recording; browser recordings are converted to WAV."
        if sf is None:
            message += " Install soundfile for FLAC/OGG support."
        raise AudioValidationError(message) from exc
    if len(samples) != frames or not np.isfinite(samples).all():
        raise AudioValidationError("Recording contains invalid or truncated audio samples.")
    mono = samples.mean(axis=1, dtype=np.float32)
    if rate != target_sample_rate:
        divisor = gcd(rate, target_sample_rate)
        mono = resample_poly(mono, target_sample_rate // divisor, rate // divisor).astype(np.float32)
    mono = np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)
    return AudioData(mono, target_sample_rate, duration, rate)
