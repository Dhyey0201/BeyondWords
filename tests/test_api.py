from io import BytesIO
from pathlib import Path
import tempfile
import unittest
import wave

from fastapi.testclient import TestClient
import numpy as np

from beyondwords.api import create_app, unavailable_predictions
from beyondwords.assemblyai import Transcript, TranscriptionError
from beyondwords.config import Settings


def fixture_audio():
    buffer = BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16000)
        target.writeframes((0.1 * np.sin(np.arange(8000) * 0.1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


class NoModels:
    ready = False

    def status(self):
        return {"ready": False, "trained": False}

    def predict(self, samples, sample_rate, transcript):
        return unavailable_predictions("No trained artifacts")


class Models(NoModels):
    ready = True

    def predict(self, samples, sample_rate, transcript):
        return [{"id": name, "label": "frustrated", "probability": 0.55, "available": True, "reason": None, "calibrated": True} for name in ("text", "audio", "combined")]


class APITests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)

    def client(self, **kwargs):
        settings = Settings(artifact_dir=self.path, web_dir=self.path)
        return TestClient(create_app(settings, predictor=kwargs.pop("predictor", NoModels()), **kwargs))

    def upload(self, client, transcript=None):
        return client.post("/api/analyze", data={"transcript": transcript} if transcript is not None else {}, files={"file": ("clip.wav", fixture_audio(), "audio/wav")})

    def test_missing_api_key_has_actionable_error(self):
        response = self.upload(self.client())
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"]["code"], "api_key_missing")

    def test_manual_transcript_operates_without_key_or_fabricated_scores(self):
        response = self.upload(self.client(), "Okay, that's fine.")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["transcript"]["source"], "manual")
        self.assertIsNone(body["uncertain"])
        self.assertTrue(all(p["probability"] is None and not p["available"] for p in body["predictions"]))
        self.assertEqual(body["timings"]["transcription_ms"], 0)
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_provider_transcript_and_prediction_contract(self):
        class Provider:
            async def transcribe(self, payload):
                if not payload.startswith(b"RIFF"):
                    raise AssertionError("Expected WAV")
                return Transcript("Okay, that's fine.", "assemblyai-stt-3-7")

        response = self.upload(self.client(predictor=Models(), transcriber=Provider()))
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["transcript"]["source"], "assemblyai")
        self.assertIs(body["uncertain"], True)
        self.assertEqual(len(body["predictions"]), 3)
        self.assertTrue(any("AssemblyAI" in warning for warning in body["warnings"]))

    def test_provider_failure_is_structured(self):
        class Provider:
            async def transcribe(self, payload):
                raise TranscriptionError("Transcription timed out.", code="provider_timeout")

        response = self.upload(self.client(transcriber=Provider()))
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json()["detail"]["code"], "provider_timeout")

    def test_invalid_audio_and_oversized_request_rejected(self):
        client = self.client()
        response = client.post("/api/analyze", data={"transcript": "hello"}, files={"file": ("text.wav", b"not audio", "audio/wav")})
        self.assertEqual(response.status_code, 422)
        response = client.post("/api/analyze", content=b"x", headers={"content-length": str(21 * 1024 * 1024)})
        self.assertEqual(response.status_code, 413)

    def test_health_does_not_leak_key(self):
        settings = Settings(assemblyai_api_key="never-leak-this", artifact_dir=self.path, web_dir=self.path)
        response = TestClient(create_app(settings, predictor=NoModels())).get("/api/health")
        self.assertTrue(response.json()["assemblyai_configured"])
        self.assertNotIn("never-leak-this", response.text)

    def test_walkthrough_is_explicitly_illustrative(self):
        result = self.client().get("/api/demo").json()
        self.assertEqual(result["mode"], "illustrative")
        self.assertIn("invented", result["disclaimer"])

    def test_cross_site_browser_requests_cannot_spend_provider_credits(self):
        response = self.client().post("/api/analyze", headers={"origin": "https://unrelated.example"}, files={"file": ("clip.wav", fixture_audio(), "audio/wav")})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["detail"]["code"], "cross_site_request")

    def test_inference_failure_returns_no_fabricated_scores(self):
        class BrokenModel(NoModels):
            def predict(self, *args):
                raise RuntimeError("bad model")

        response = self.upload(self.client(predictor=BrokenModel()), "hello")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(all(not p["available"] for p in response.json()["predictions"]))
