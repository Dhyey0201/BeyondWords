"""Frozen WavLM mean/std embeddings. Model downloads occur only on explicit use."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from ..audio import decode_audio
from .dataset import load_manifest, manifest_fingerprint, validate_splits

DEFAULT_MODEL = "microsoft/wavlm-base-plus"
DEFAULT_REVISION = "4c66d4806a428f2e922ccfa1a962776e232d487b"


class WavLMExtractor:
    """Lazy optional encoder, pooling frame representations over short windows."""

    def __init__(self, model_id: str = DEFAULT_MODEL, local_files_only: bool = True, device: str = "cpu",
                 revision: str | None = None):
        self.model_id = model_id
        self.local_files_only = local_files_only
        self.device = device
        self.revision = revision or (DEFAULT_REVISION if model_id == DEFAULT_MODEL else None)
        self.resolved_revision = self.revision
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoFeatureExtractor, AutoModel
        except ImportError as exc:
            raise RuntimeError("WavLM requires the optional ML dependencies: pip install -e '.[ml]'") from exc
        kwargs = {"local_files_only": self.local_files_only}
        if self.revision:
            kwargs["revision"] = self.revision
        processor = AutoFeatureExtractor.from_pretrained(self.model_id, **kwargs)
        model = AutoModel.from_pretrained(self.model_id, **kwargs)
        model.to(self.device).eval()
        self.resolved_revision = getattr(model.config, "_commit_hash", None) or self.revision
        self._processor = processor
        self._model = model

    def extract(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        self._load()
        import torch

        wave = np.asarray(samples, dtype=np.float32)
        if wave.ndim != 1 or not np.isfinite(wave).all() or len(wave) == 0:
            raise ValueError("Encoder expects a finite, nonempty mono waveform")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if sample_rate != 16000:
            divisor = int(np.gcd(sample_rate, 16000))
            wave = resample_poly(wave, 16000 // divisor, sample_rate // divisor).astype(np.float32)
        if len(wave) < 800:
            raise ValueError("Audio must contain at least 50 milliseconds")
        if len(wave) > 16000 * 60:
            raise ValueError("Use clips at most 60 seconds long")
        # Fixed, nonoverlapping windows bound transformer memory for long clips.
        # Aggregate all encoded frames, not the unweighted means of windows.
        count = 0
        total = None
        squared = None
        with torch.inference_mode():
            for start in range(0, len(wave), 16000 * 8):
                segment = wave[start:start + 16000 * 8]
                if len(segment) < 800:
                    segment = np.pad(segment, (0, 800 - len(segment)))
                inputs = self._processor(segment, sampling_rate=16000, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                frames = self._model(**inputs).last_hidden_state[0].float().cpu().numpy().astype(np.float64)
                this_sum = frames.sum(axis=0)
                this_squared = np.square(frames).sum(axis=0)
                total = this_sum if total is None else total + this_sum
                squared = this_squared if squared is None else squared + this_squared
                count += len(frames)
        mean = total / count
        std = np.sqrt(np.maximum(squared / count - np.square(mean), 0))
        return np.concatenate([mean, std]).astype(np.float32)


def load_waveform(path: str | Path) -> tuple[np.ndarray, int]:
    audio = decode_audio(Path(path).read_bytes())
    return audio.samples, audio.sample_rate


def save_feature_cache(path: str | Path, clip_ids: list[str], features: np.ndarray, metadata: dict[str, Any]) -> None:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or len(clip_ids) != matrix.shape[0] or not np.isfinite(matrix).all():
        raise ValueError("Features must be a finite [clips, dimensions] matrix")
    if len(set(clip_ids)) != len(clip_ids):
        raise ValueError("Feature clip_ids must be unique")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # File object prevents numpy silently appending a second '.npz' suffix.
    with target.open("wb") as stream:
        np.savez_compressed(stream, clip_ids=np.asarray(clip_ids, dtype=str), features=matrix,
                            metadata=np.asarray(json.dumps(metadata, allow_nan=False)))


def load_feature_cache(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as cache:
        ids = cache["clip_ids"].astype(str).tolist()
        matrix = np.asarray(cache["features"], dtype=np.float32)
        metadata = json.loads(str(cache["metadata"].item()))
    if matrix.ndim != 2 or len(ids) != matrix.shape[0] or not np.isfinite(matrix).all():
        raise ValueError("Invalid feature cache matrix")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate clip IDs in feature cache")
    if int(metadata.get("feature_dimension", matrix.shape[1])) != matrix.shape[1]:
        raise ValueError("Feature cache dimension does not match its metadata")
    return dict(zip(ids, matrix)), metadata


def validate_cache_records(records: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    """Validate individual rows, allowing an external test-only manifest subset.

    Cached embeddings do not establish label correctness; these fingerprints
    only ensure the user is training on the same row identities and labels
    that accompanied extraction. Changed annotations require a new cache.
    """
    row_hashes = metadata.get("record_sha256", {})
    audio_hashes = metadata.get("audio_sha256", {})
    identities_verified = 0
    audio_verified = 0
    audio_unavailable = 0
    for row in records:
        identifier = row["clip_id"]
        if row_hashes:
            if identifier not in row_hashes or manifest_fingerprint([row]) != row_hashes[identifier]:
                raise ValueError(f"Manifest changed after feature extraction for clip {identifier}; regenerate the cache")
            identities_verified += 1
        digest = audio_hashes.get(identifier)
        if digest:
            source = Path(row["clip_path"]) if row["clip_path"] else None
            if source is not None and source.is_file():
                if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Audio changed after feature extraction for clip {identifier}")
                audio_verified += 1
            else:
                audio_unavailable += 1
    warnings = []
    if not row_hashes:
        warnings.append("Feature cache has no per-clip manifest fingerprints; source identities are unverified.")
    if not audio_hashes:
        warnings.append("Feature cache has no source audio hashes; audio integrity is unverified.")
    if audio_unavailable:
        warnings.append(f"Source audio unavailable for {audio_unavailable} cached clips; byte hashes could not be rechecked.")
    return {"manifest_rows_verified": identities_verified, "audio_files_verified": audio_verified,
            "source_audio_unavailable": audio_unavailable, "warnings": warnings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--revision", help="Optional Hugging Face commit SHA for reproducible encoder weights")
    parser.add_argument("--local-files-only", action="store_true", help="Forbid Hugging Face downloads")
    args = parser.parse_args()
    records = load_manifest(args.manifest, require_audio=True)
    validate_splits(records)
    extractor = WavLMExtractor(args.model, local_files_only=args.local_files_only, device=args.device,
                               revision=args.revision)
    rows = []
    hashes = {}
    for index, record in enumerate(records):
        samples, rate = load_waveform(record["clip_path"])
        rows.append(extractor.extract(samples, rate))
        hashes[record["clip_id"]] = hashlib.sha256(Path(record["clip_path"]).read_bytes()).hexdigest()
        print(f"Encoded {index + 1}/{len(records)}: {record['clip_id']}", flush=True)
    features = np.stack(rows)
    metadata = {"schema_version": 1, "audio_model_id": args.model, "feature_dimension": features.shape[1],
                "audio_model_revision": extractor.resolved_revision,
                "pooling": "mean_std", "window_seconds": 8, "sample_rate": 16000,
                "manifest_sha256": manifest_fingerprint(records), "audio_sha256": hashes,
                "record_sha256": {row["clip_id"]: manifest_fingerprint([row]) for row in records}}
    save_feature_cache(args.output, [record["clip_id"] for record in records], features, metadata)
    print(f"Saved {features.shape[0]} embeddings to {args.output}")


if __name__ == "__main__":
    main()
