from io import BytesIO
import unittest
from unittest.mock import patch
import wave

import numpy as np

from beyondwords.audio import AudioValidationError, decode_audio


def wav_bytes(seconds=0.5, rate=16000, channels=1):
    values = 0.15 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * rate)) / rate)
    if channels > 1:
        values = np.repeat(values[:, None], channels, axis=1)
    output = BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes((values * 32767).astype("<i2").tobytes())
    return output.getvalue()


class AudioTests(unittest.TestCase):
    def test_stereo_audio_is_mixed_and_resampled(self):
        audio = decode_audio(wav_bytes(rate=48000, channels=2))
        self.assertEqual(audio.samples.shape, (8000,))
        self.assertEqual(audio.sample_rate, 16000)
        self.assertEqual(audio.original_sample_rate, 48000)
        self.assertEqual(audio.duration_seconds, 0.5)
        self.assertEqual(audio.samples.dtype, np.float32)
        self.assertTrue(np.isfinite(audio.samples).all())
        with wave.open(BytesIO(audio.to_wav()), "rb") as source:
            self.assertEqual(source.getsampwidth(), 2)

    def test_invalid_recordings_are_rejected(self):
        for payload in (b"", b"not audio", b"RIFFbroken"):
            with self.subTest(payload=payload), self.assertRaises(AudioValidationError):
                decode_audio(payload)

    def test_upload_limit_is_checked_before_decode(self):
        with self.assertRaisesRegex(AudioValidationError, "upload limit"):
            decode_audio(b"x" * 100, max_bytes=50)

    def test_duration_limit_is_checked_from_header(self):
        with self.assertRaisesRegex(AudioValidationError, "too long"):
            decode_audio(wav_bytes(seconds=1), max_seconds=0.5)

    def test_truncated_samples_rejected(self):
        with self.assertRaises(AudioValidationError):
            decode_audio(wav_bytes()[:30])

    def test_pcm_fallback_without_optional_soundfile(self):
        with patch("beyondwords.audio.sf", None):
            audio = decode_audio(wav_bytes())
        self.assertEqual(audio.samples.shape, (8000,))
        self.assertAlmostEqual(float(np.max(audio.samples)), 0.15, places=3)

    def test_truncated_pcm_data_rejected_before_inference(self):
        with patch("beyondwords.audio.sf", None), self.assertRaisesRegex(AudioValidationError, "truncated"):
            decode_audio(wav_bytes()[:-100])
