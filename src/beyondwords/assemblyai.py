"""Small bounded asynchronous AssemblyAI client; no SDK version coupling."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx


class TranscriptionError(RuntimeError):
    """A sanitized actionable provider error, safe to return to the local UI."""

    def __init__(self, message: str, *, code: str = "transcription_failed"):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Transcript:
    text: str
    model: str


class AssemblyAIClient:
    def __init__(
        self,
        api_key: str,
        model: str = "assemblyai-stt-3-7",
        *,
        timeout_seconds: float = 120.0,
        poll_interval: float = 0.75,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.poll_interval = poll_interval
        self.transport = transport

    async def _request(self, client: httpx.AsyncClient, method: str, path: str, **kwargs: Any) -> dict:
        # POST is intentionally never retried: retrying a submitted transcription can bill twice.
        attempts = 3 if method == "GET" else 1
        for attempt in range(attempts):
            try:
                response = await client.request(method, path, **kwargs)
            except httpx.RequestError as exc:
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.3 * (attempt + 1))
                    continue
                raise TranscriptionError("Could not reach AssemblyAI. Check your connection and try again.", code="provider_unreachable") from exc
            if response.status_code in {401, 403}:
                raise TranscriptionError("AssemblyAI rejected the API key. Check ASSEMBLYAI_API_KEY on the server.", code="provider_authentication")
            if response.status_code in {429, 502, 503, 504} and attempt + 1 < attempts:
                await asyncio.sleep(0.4 * (attempt + 1))
                continue
            if response.status_code == 429:
                raise TranscriptionError("AssemblyAI is rate limiting requests. Wait briefly and try again.", code="provider_rate_limit")
            if response.is_error:
                raise TranscriptionError("AssemblyAI could not process this request. Check model availability and account access.", code="provider_request_rejected")
            try:
                body = response.json()
            except ValueError as exc:
                raise TranscriptionError("AssemblyAI returned an invalid response.", code="provider_invalid_response") from exc
            if not isinstance(body, dict):
                raise TranscriptionError("AssemblyAI returned an invalid response.", code="provider_invalid_response")
            return body
        raise TranscriptionError("AssemblyAI request failed.")

    async def transcribe(self, wav_payload: bytes) -> Transcript:
        if not self.api_key:
            raise TranscriptionError("Set ASSEMBLYAI_API_KEY or provide a transcript.", code="api_key_missing")
        try:
            async with asyncio.timeout(self.timeout_seconds):
                async with httpx.AsyncClient(
                    base_url="https://api.assemblyai.com/v2/",
                    headers={"authorization": self.api_key},
                    timeout=httpx.Timeout(min(30.0, self.timeout_seconds)),
                    transport=self.transport,
                    follow_redirects=False,
                ) as client:
                    upload = await self._request(client, "POST", "upload", content=wav_payload, headers={"content-type": "application/octet-stream"})
                    upload_url = upload.get("upload_url")
                    if not isinstance(upload_url, str) or not upload_url.startswith("https://"):
                        raise TranscriptionError("AssemblyAI did not return an audio upload URL.", code="provider_invalid_response")
                    result = await self._request(client, "POST", "transcript", json={
                        "audio_url": upload_url,
                        "speech_models": [self.model],
                        "language_detection": True,
                        "disfluencies": True,
                        "format_text": False,
                    })
                    transcript_id = result.get("id")
                    if not isinstance(transcript_id, str) or not transcript_id or not all(c.isalnum() or c in "-_" for c in transcript_id):
                        raise TranscriptionError("AssemblyAI did not return a valid transcript ID.", code="provider_invalid_response")
                    while True:
                        status = result.get("status")
                        if status == "completed":
                            text = result.get("text") or ""
                            if not isinstance(text, str):
                                raise TranscriptionError("AssemblyAI returned an invalid transcript.", code="provider_invalid_response")
                            used = result.get("speech_model_used")
                            return Transcript(text=text, model=used if isinstance(used, str) else self.model)
                        if status == "error":
                            raise TranscriptionError("AssemblyAI could not transcribe the recording. Try a clearer speech clip.")
                        await asyncio.sleep(self.poll_interval)
                        result = await self._request(client, "GET", f"transcript/{transcript_id}")
        except TimeoutError as exc:
            raise TranscriptionError("Transcription timed out. Try a shorter recording or provide a transcript.", code="provider_timeout") from exc
