"""Runtime heads: return unavailable explicitly until real task models are trained."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)
INTENSITY_FILENAME = "intensity.joblib"
INTENSITY_TASK = "perceived_frustration_intensity"
HEADS = ("text", "audio", "combined")


class Predictor:
    def __init__(self, artifact_dir: str | Path):
        self.artifact_dir = Path(artifact_dir)
        self._bundle = None
        self._intensity = False
        self._load_attempted = False
        self._artifact_error = None
        self._extractor = None
        self._lock = Lock()

    def _load_bundle(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        path = self.artifact_dir / "model.joblib"
        if not path.is_file():
            path = self.artifact_dir / INTENSITY_FILENAME
            if not path.is_file():
                return
        try:
            import joblib
            bundle = joblib.load(path)
            if bundle.get("schema_version") != 1 or not isinstance(bundle.get("models"), dict):
                raise ValueError("Unsupported model artifact")
            is_intensity = path.name == INTENSITY_FILENAME
            if not isinstance(bundle.get("metadata"), dict):
                raise ValueError("Incomplete model artifact")
            if is_intensity and bundle["metadata"].get("task") != INTENSITY_TASK:
                raise ValueError("Invalid intensity artifact task")
            if not is_intensity and not isinstance(bundle.get("calibrators"), dict):
                raise ValueError("Missing model calibrators")
            self._bundle = bundle
            self._intensity = is_intensity
        except Exception:
            LOGGER.exception("Could not load local BeyondWords model artifact")
            self._artifact_error = "The local model artifact could not be loaded. Check package versions and retrain."

    @property
    def ready(self) -> bool:
        self._load_bundle()
        return bool(self._bundle and self._bundle["models"])

    def status(self) -> dict[str, Any]:
        self._load_bundle()
        trained = set(self._bundle["models"]) if self._bundle else set()
        return {
            "artifacts_present": any((self.artifact_dir / name).is_file() for name in ("model.joblib", INTENSITY_FILENAME)),
            "task": INTENSITY_TASK if self._intensity else "listener_perceived_expressed_frustration",
            "trained": bool(trained), "models": {head: head in trained for head in HEADS},
            "audio_encoder_loaded": self._extractor is not None and self._extractor._model is not None,
            "audio_requires_local_encoder": bool({"audio", "combined"} & trained),
            "model_downloads_allowed": os.getenv("BEYONDWORDS_ALLOW_MODEL_DOWNLOAD", "false").lower() == "true",
            "calibration": "not_applicable" if self._intensity else "fitted_on_validation" if trained else "not_fitted",
            "calibration_validated": bool(self._bundle and self._bundle["metadata"].get("calibration_validated", False)),
            "error": self._artifact_error,
        }

    @staticmethod
    def _unavailable(head: str, reason: str) -> dict[str, Any]:
        return {"id": head, "label": None, "probability": None, "available": False,
                "reason": reason, "calibrated": False}

    def predict(self, samples: np.ndarray, sample_rate: int, transcript: str) -> list[dict[str, Any]]:
        # Serialize encoder initialization and inference; concurrent requests do
        # not race model loading or unexpectedly multiply CPU/GPU memory use.
        with self._lock:
            return self._predict(samples, sample_rate, transcript)

    def _predict(self, samples: np.ndarray, sample_rate: int, transcript: str) -> list[dict[str, Any]]:
        self._load_bundle()
        if self._bundle is None:
            reason = self._artifact_error or "No trained frustration model is installed. Follow the data and training guide."
            return [self._unavailable(head, reason) for head in HEADS]
        from .train import predict_bundle

        features = None
        audio_error = None
        if {"audio", "combined"} & set(self._bundle["models"]):
            try:
                from .features import DEFAULT_MODEL, WavLMExtractor
                model_id = self._bundle["metadata"].get("audio_model_id") or DEFAULT_MODEL
                if self._extractor is None:
                    self._extractor = WavLMExtractor(
                        model_id,
                        local_files_only=os.getenv("BEYONDWORDS_ALLOW_MODEL_DOWNLOAD", "false").lower() != "true",
                        revision=self._bundle["metadata"].get("audio_model_revision"),
                    )
                features = self._extractor.extract(samples, sample_rate)[None, :]
            except Exception:
                LOGGER.exception("Audio encoder unavailable")
                audio_error = ("Audio encoder is unavailable. Install the ML extra and cache the exact WavLM model "
                               "used for training; runtime downloads are disabled by default.")
        if self._intensity:
            from .intensity import predict
            scores = predict(self._bundle, [transcript] if transcript.strip() else None, features)
            return [
                {"id": head, "available": True, "intensity": float(scores[head][0]),
                 "probability": None, "label": None, "reason": None, "calibrated": False}
                if head in scores else
                self._unavailable(head, audio_error if head != "text" and audio_error
                                  else "A transcript or audio encoder is required for this head.")
                for head in HEADS
            ]
        probabilities = predict_bundle(self._bundle, [transcript or ""], features)
        results = []
        for head in HEADS:
            if head not in self._bundle["models"]:
                results.append(self._unavailable(head, "This head has not been trained; provide labeled audio features and retrain."))
            elif head in ("text", "combined") and not transcript.strip():
                results.append(self._unavailable(head, "A transcript is required for this head."))
            elif head in ("audio", "combined") and audio_error:
                results.append(self._unavailable(head, audio_error))
            elif head not in probabilities:
                results.append(self._unavailable(head, "A required input or fitted calibrator is unavailable."))
            else:
                probability = float(probabilities[head][0])
                results.append({"id": head, "label": "frustrated" if probability >= 0.5 else "not_frustrated",
                                "probability": probability, "available": True, "reason": None, "calibrated": True})
        return results
