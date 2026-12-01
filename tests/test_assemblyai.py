import asyncio
import json
import unittest

import httpx

from beyondwords.assemblyai import AssemblyAIClient, TranscriptionError


class AssemblyAITests(unittest.TestCase):
    def test_upload_submit_poll_includes_model_and_verbatim_options(self):
        calls = []

        def handler(request):
            calls.append(request)
            self.assertEqual(request.headers["authorization"], "test-secret")
            if request.url.path == "/v2/upload":
                self.assertEqual(request.headers["content-type"], "application/octet-stream")
                self.assertEqual(request.content, b"wav-bytes")
                return httpx.Response(200, json={"upload_url": "https://cdn.assemblyai.com/upload/a"})
            if request.method == "POST":
                body = json.loads(request.content)
                self.assertEqual(body["speech_models"], ["assemblyai-stt-3-7"])
                self.assertIs(body["disfluencies"], True)
                self.assertIs(body["format_text"], False)
                return httpx.Response(200, json={"id": "job-123", "status": "queued"})
            return httpx.Response(200, json={"id": "job-123", "status": "completed", "text": "Okay, that's fine.", "speech_model_used": "assemblyai-stt-3-7"})

        client = AssemblyAIClient("test-secret", poll_interval=0, transport=httpx.MockTransport(handler))
        result = asyncio.run(client.transcribe(b"wav-bytes"))
        self.assertEqual(result.text, "Okay, that's fine.")
        self.assertEqual(len(calls), 3)

    def test_provider_error_body_is_not_exposed(self):
        client = AssemblyAIClient("secret", transport=httpx.MockTransport(lambda _: httpx.Response(401, json={"error": "secret sensitive data"})))
        with self.assertRaises(TranscriptionError) as info:
            asyncio.run(client.transcribe(b"wav"))
        self.assertEqual(info.exception.code, "provider_authentication")
        self.assertNotIn("sensitive data", str(info.exception))

    def test_submit_is_not_retried_on_failure(self):
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(503, json={})

        client = AssemblyAIClient("secret", transport=httpx.MockTransport(handler))
        with self.assertRaises(TranscriptionError):
            asyncio.run(client.transcribe(b"wav"))
        self.assertEqual(len(calls), 1)

    def test_malformed_response_is_rejected(self):
        client = AssemblyAIClient("secret", transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[])))
        with self.assertRaisesRegex(TranscriptionError, "invalid response"):
            asyncio.run(client.transcribe(b"wav"))

    def test_polling_times_out(self):
        def handler(request):
            if request.url.path.endswith("upload"):
                return httpx.Response(200, json={"upload_url": "https://cdn.assemblyai.com/a"})
            return httpx.Response(200, json={"id": "job", "status": "processing"})

        client = AssemblyAIClient("secret", timeout_seconds=0.02, poll_interval=0.01, transport=httpx.MockTransport(handler))
        with self.assertRaises(TranscriptionError) as info:
            asyncio.run(client.transcribe(b"wav"))
        self.assertEqual(info.exception.code, "provider_timeout")

    def test_empty_key_is_rejected_before_network(self):
        with self.assertRaises(TranscriptionError) as info:
            asyncio.run(AssemblyAIClient("").transcribe(b"wav"))
        self.assertEqual(info.exception.code, "api_key_missing")
