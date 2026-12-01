"""Local BeyondWords API and static application server."""
from __future__ import annotations

from functools import lru_cache
import logging
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from anyio import CapacityLimiter, WouldBlock
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .assemblyai import AssemblyAIClient, TranscriptionError
from .audio import AudioValidationError, decode_audio
from .config import Settings


logger = logging.getLogger(__name__)
MODEL_IDS = ("text", "audio", "combined")


def unavailable_predictions(reason: str) -> list[dict[str, Any]]:
    return [{"id": model, "label": None, "probability": None, "available": False, "reason": reason, "calibrated": False} for model in MODEL_IDS]


class MissingPredictor:
    ready = False

    def status(self) -> dict:
        return {"ready": False, "reason": "Train model artifacts and install the ML dependencies to enable predictions."}

    def predict(self, samples: Any, sample_rate: int, transcript: str) -> list[dict]:
        return unavailable_predictions(self.status()["reason"])


@lru_cache(maxsize=4)
def load_predictor(artifact_dir: Path) -> Any:
    try:
        from .ml.inference import Predictor
    except ImportError:
        return MissingPredictor()
    return Predictor(artifact_dir)


def create_app(settings: Settings | None = None, *, predictor: Any = None, transcriber: Any = None) -> FastAPI:
    configuration = settings or Settings.from_env()
    app = FastAPI(title="BeyondWords", version="0.1.0", description="A focused experiment in perceived frustration from speech.")
    app.state.settings = configuration
    capacity = int(os.getenv("BEYONDWORDS_CONCURRENT_ANALYSES", "0"))
    if capacity < 0:
        raise ValueError("BEYONDWORDS_CONCURRENT_ANALYSES must be zero or positive")
    analysis_limit = CapacityLimiter(capacity) if capacity else None

    @app.middleware("http")
    async def limit_analysis(request: Any, call_next: Any) -> Any:
        if analysis_limit is None or request.method != "POST" or request.url.path != "/api/analyze":
            return await call_next(request)
        try:
            analysis_limit.acquire_nowait()
        except WouldBlock:
            return JSONResponse(status_code=503, content={"detail": {
                "code": "analysis_busy", "message": "Analysis is busy. Try again in a moment."
            }}, headers={"Retry-After": "3", "Cache-Control": "no-store"})
        try:
            return await call_next(request)
        finally:
            analysis_limit.release()


    def get_predictor() -> Any:
        return predictor if predictor is not None else load_predictor(configuration.artifact_dir)

    @app.middleware("http")
    async def local_limits_and_headers(request: Any, call_next: Any) -> Any:
        # Block browser cross-site requests from spending the server's API credits.
        origin = request.headers.get("origin")
        if request.method == "POST" and request.url.path.startswith("/api/") and origin:
            parsed_origin = urlsplit(origin)
            expected_origin = f"{request.url.scheme}://{request.headers.get('host', '')}".lower()
            actual_origin = f"{parsed_origin.scheme}://{parsed_origin.netloc}".lower()
            if actual_origin != expected_origin:
                return JSONResponse(status_code=403, content={"detail": {"code": "cross_site_request", "message": "Open BeyondWords from this server to analyze a recording."}})
        content_length = request.headers.get("content-length")
        if request.url.path == "/api/analyze" and content_length:
            try:
                too_large = int(content_length) > configuration.max_audio_bytes + 128 * 1024
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": {"code": "invalid_content_length", "message": "Invalid request length."}})
            if too_large:
                return JSONResponse(status_code=413, content={"detail": {"code": "file_too_large", "message": "Upload a recording smaller than 20 MB."}})
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    async def health() -> dict:
        current = get_predictor()
        return {
            "status": "ok",
            "assemblyai_configured": bool(configuration.assemblyai_api_key),
            "assemblyai_model": configuration.assemblyai_model,
            "models": current.status(),
            "ready": bool(current.ready),
            "limits": {"max_bytes": configuration.max_audio_bytes, "max_seconds": configuration.max_audio_seconds},
            "privacy": "Recordings are not kept by this application after the request. AssemblyAI receives audio only when a transcript is not supplied.",
        }

    @app.get("/api/demo")
    async def demo() -> dict:
        return {
            "mode": "illustrative",
            "disclaimer": "Interface walkthrough only. These are invented example scores, not model results or recorded speech.",
            "examples": [
                {"id": "calm", "title": "Same words, calm delivery", "text": "Okay, that's fine.", "delivery": "Imagine a relaxed, conversational delivery.", "probabilities": {"text": 0.46, "audio": 0.14, "combined": 0.18}},
                {"id": "tense", "title": "Same words, tense delivery", "text": "Okay, that's fine.", "delivery": "Imagine a tense, clipped delivery.", "probabilities": {"text": 0.46, "audio": 0.79, "combined": 0.76}},
            ],
        }

    @app.post("/api/analyze")
    async def analyze(file: UploadFile = File(...), transcript: str | None = Form(None)) -> dict:
        started = time.perf_counter()
        try:
            payload = await file.read(configuration.max_audio_bytes + 1)
        finally:
            await file.close()
        if len(payload) > configuration.max_audio_bytes:
            raise HTTPException(413, detail={"code": "file_too_large", "message": "Upload a recording smaller than 20 MB."})
        try:
            audio = await run_in_threadpool(decode_audio, payload, max_bytes=configuration.max_audio_bytes, max_seconds=configuration.max_audio_seconds)
        except AudioValidationError as exc:
            raise HTTPException(422, detail={"code": "invalid_audio", "message": str(exc)}) from exc
        text = (transcript or "").strip()
        if len(text) > 20_000:
            raise HTTPException(422, detail={"code": "transcript_too_long", "message": "Keep the transcript under 20,000 characters."})
        transcript_source, used_model, transcription_ms = "manual", None, 0.0
        warnings: list[str] = []
        if not text:
            if not configuration.assemblyai_api_key and transcriber is None:
                raise HTTPException(409, detail={"code": "api_key_missing", "message": "Set ASSEMBLYAI_API_KEY on the server, or paste the clip's transcript to analyze without sending audio to AssemblyAI."})
            provider = transcriber or AssemblyAIClient(configuration.assemblyai_api_key, configuration.assemblyai_model, timeout_seconds=configuration.provider_timeout_seconds)
            provider_start = time.perf_counter()
            try:
                result = await provider.transcribe(audio.to_wav())
            except TranscriptionError as exc:
                code = 504 if exc.code == "provider_timeout" else 502
                raise HTTPException(code, detail={"code": exc.code, "message": str(exc)}) from exc
            text, used_model, transcript_source = result.text, result.model, "assemblyai"
            transcription_ms = (time.perf_counter() - provider_start) * 1000
            warnings.append("This recording was sent to AssemblyAI; provider-side storage follows your account settings and AssemblyAI policy.")
            if not text:
                warnings.append("No speech transcript was returned. Text and combined predictions may be unavailable.")
        inference_start = time.perf_counter()
        try:
            predictions = await run_in_threadpool(get_predictor().predict, audio.samples, audio.sample_rate, text)
        except Exception:
            logger.exception("Model inference failed")
            predictions = unavailable_predictions("Model inference failed. Check the server logs, ML dependencies, and local model cache.")
            warnings.append("Inference failed; no prediction scores were produced.")
        inference_ms = (time.perf_counter() - inference_start) * 1000
        intensity = any(p.get("intensity") is not None for p in predictions)
        if intensity:
            warnings.append("Intensity estimates come from a small HaessigDB pilot of acted English speech.")
        combined = next((p for p in predictions if p["id"] == "combined" and p.get("available")), None)
        uncertain = None
        if combined and combined.get("calibrated") and isinstance(combined.get("probability"), (float, int)):
            uncertain = configuration.uncertainty_lower <= combined["probability"] <= configuration.uncertainty_upper
            warnings.append("The review band is a configurable demo policy, not a validated operating threshold.")
        if not any(p.get("available") for p in predictions):
            warnings.append("No trained model is available. Run the training workflow to produce genuine predictions.")
        return {
            "id": str(uuid4()), "status": "completed", "mode": "live",
            "transcript": {"text": text, "source": transcript_source, "model": used_model},
            "predictions": predictions, "uncertain": uncertain,
            "score_type": "intensity" if intensity else "probability",
            "timings": {"total_ms": round((time.perf_counter() - started) * 1000, 2), "transcription_ms": round(transcription_ms, 2), "inference_ms": round(inference_ms, 2)},
            "audio": {"duration_seconds": round(audio.duration_seconds, 3), "sample_rate": audio.sample_rate},
            "warnings": warnings,
        }

    if configuration.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=configuration.web_dir, html=True), name="web")
    else:
        @app.get("/")
        async def no_frontend() -> dict:
            return {"name": "BeyondWords", "message": "Frontend not found. Set BEYONDWORDS_WEB_DIR to the project web directory.", "docs": "/docs"}
    return app


app = create_app()
