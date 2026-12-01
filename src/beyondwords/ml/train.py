"""Train interpretable modality baselines; calibrate on a disjoint validation set."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .dataset import load_manifest, manifest_fingerprint, validate_splits
from .features import load_feature_cache, validate_cache_records

MODEL_FILENAME = "model.joblib"


def _binary_labels(rows: list[dict[str, Any]], split: str) -> np.ndarray:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    if len(np.unique(labels)) != 2:
        raise ValueError(f"The {split} split needs examples of both classes; add labeled speakers")
    return labels


def _classifier(seed: int) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=2000, random_state=seed, solver="liblinear")


def predict_bundle(bundle: dict[str, Any], transcripts: list[str],
                   audio_features: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return validation-calibrated P(listener-perceived frustration).

    Audio features must use the identical encoder/pooling recorded in metadata.
    This helper does not download or load any speech model.
    """
    if not transcripts:
        return {}
    matrices: dict[str, Any] = {}
    text_matrix = None
    if bundle.get("text_vectorizer") is not None:
        text_matrix = bundle["text_vectorizer"].transform(transcripts)
        matrices["text"] = text_matrix
    if audio_features is not None and bundle.get("audio_scaler") is not None:
        features = np.asarray(audio_features, dtype=np.float32)
        expected = int(bundle["metadata"]["feature_dimension"])
        if features.ndim != 2 or features.shape != (len(transcripts), expected) or not np.isfinite(features).all():
            raise ValueError(f"Expected finite audio features with shape ({len(transcripts)}, {expected})")
        audio_matrix = bundle["audio_scaler"].transform(features)
        matrices["audio"] = audio_matrix
        if text_matrix is not None:
            matrices["combined"] = sparse.hstack([text_matrix, sparse.csr_matrix(audio_matrix)], format="csr")
    result = {}
    for name, matrix in matrices.items():
        model = bundle["models"].get(name)
        calibrator = bundle["calibrators"].get(name)
        if model is not None and calibrator is not None:
            scores = np.asarray(model.decision_function(matrix)).reshape(-1, 1)
            result[name] = calibrator.predict_proba(scores)[:, 1]
    return result


def train_models(manifest: str | Path, features: str | Path | None,
                 output: str | Path, strict_script_split: bool = False, seed: int = 42) -> dict[str, Any]:
    rows = load_manifest(manifest)
    split_report = validate_splits(rows, strict_scripts=strict_script_split)
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    y_train = _binary_labels(train_rows, "train")
    y_validation = _binary_labels(validation_rows, "validation")
    if any(not row["transcript"] for row in train_rows + validation_rows):
        raise ValueError("Training and validation rows need a nonempty transcript for comparable text baselines")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w+\b")
    train_text = vectorizer.fit_transform([row["transcript"] for row in train_rows])
    validation_text = vectorizer.transform([row["transcript"] for row in validation_rows])
    matrices = {"text": (train_text, validation_text)}
    audio_scaler = None
    cache_metadata: dict[str, Any] = {}
    cache: dict[str, np.ndarray] = {}
    verified_hashes = 0
    provenance: dict[str, Any] = {}
    if features is not None:
        cache, cache_metadata = load_feature_cache(features)
        absent = [row["clip_id"] for row in train_rows + validation_rows if row["clip_id"] not in cache]
        if absent:
            raise ValueError(f"Feature cache is missing {len(absent)} training/validation clips")
        provenance = validate_cache_records(train_rows + validation_rows, cache_metadata)
        hashes = cache_metadata.get("audio_sha256", {})
        hash_owners: dict[str, set[str]] = {}
        for row in rows:
            digest = hashes.get(row["clip_id"])
            if digest:
                hash_owners.setdefault(digest, set()).add(row["split"])
                local_path = Path(row["clip_path"]) if row["clip_path"] else None
                if local_path is not None and local_path.is_file():
                    if hashlib.sha256(local_path.read_bytes()).hexdigest() != digest:
                        raise ValueError(f"Audio changed after feature extraction for clip {row['clip_id']}")
                    verified_hashes += 1
        if any(len(splits) > 1 for splits in hash_owners.values()):
            raise ValueError("Split leakage: identical audio hashes cross splits")
        train_audio = np.stack([cache[row["clip_id"]] for row in train_rows])
        validation_audio = np.stack([cache[row["clip_id"]] for row in validation_rows])
        audio_scaler = StandardScaler().fit(train_audio)
        train_audio = audio_scaler.transform(train_audio)
        validation_audio = audio_scaler.transform(validation_audio)
        matrices["audio"] = (train_audio, validation_audio)
        matrices["combined"] = (
            sparse.hstack([train_text, sparse.csr_matrix(train_audio)], format="csr"),
            sparse.hstack([validation_text, sparse.csr_matrix(validation_audio)], format="csr"),
        )
    models = {}
    calibrators = {}
    for name, (fit_matrix, validation_matrix) in matrices.items():
        model = _classifier(seed).fit(fit_matrix, y_train)
        # Platt-style sigmoid trained only on validation predictions. Calibration
        # still needs an independent test set to measure whether it helped.
        scores = np.asarray(model.decision_function(validation_matrix)).reshape(-1, 1)
        # Two weighted binary rows per clip exactly implement cross-entropy
        # against a soft listener vote fraction. Each clip has equal total
        # weight, so extra annotators do not make one recording dominate.
        votes = np.asarray([row["frustration_rating"] for row in validation_rows])
        calibrator = _classifier(seed).fit(
            np.repeat(scores, 2, axis=0), np.tile([0, 1], len(scores)),
            sample_weight=np.column_stack([1 - votes, votes]).reshape(-1),
        )
        models[name] = model
        calibrators[name] = calibrator
    metadata: dict[str, Any] = {
        "schema_version": 1, "task": "listener_perceived_expressed_frustration",
        "created_at": datetime.now(timezone.utc).isoformat(), "seed": seed,
        "hard_label_rule": "frustration_rating >= 0.5; ties are positive",
        "label_note": "Listener judgments describe perceived expression, not internal emotional state.",
        "training_objective": "binary logistic regression on majority labels; soft votes retained for evaluation",
        "calibration": "Platt sigmoid fitted to validation listener vote fractions via weighted binary loss",
        "calibrated": True, "calibration_validated": False,
        "manifest_sha256": manifest_fingerprint(rows), "splits": split_report,
        "audio_model_id": cache_metadata.get("audio_model_id", cache_metadata.get("model_id")),
        "audio_model_revision": cache_metadata.get("audio_model_revision"),
        "feature_dimension": (next(iter(cache.values())).shape[0] if cache else None),
        "pooling": cache_metadata.get("pooling", "mean_std") if cache else None,
        "audio_hashes_verified": verified_hashes,
        "cache_provenance": provenance,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__},
        "heads": sorted(models),
        "test_used_for_training_or_calibration": False,
        "warnings": (["Sentences/scripts overlap across splits; no claim of script generalization."]
                     if split_report["script_overlap"] else []),
    }
    if not cache:
        metadata["warnings"].append("Text-only training: no audio or combined head was fitted.")
    metadata["warnings"].extend(provenance.get("warnings", []))
    for split, split_rows in (("train", train_rows), ("validation", validation_rows)):
        for column in ("speaker_id", "recording_id", "clip_id", "script_id"):
            key = {"speaker_id": "speaker_ids", "recording_id": "recording_ids", "clip_id": "clip_ids", "script_id": "script_ids"}[column]
            metadata[f"{split}_{key}"] = sorted({row[column] for row in split_rows if row[column]})
        metadata[f"{split}_audio_sha256"] = sorted({cache_metadata.get("audio_sha256", {}).get(row["clip_id"])
                                                     for row in split_rows
                                                     if cache_metadata.get("audio_sha256", {}).get(row["clip_id"])})
    bundle = {"schema_version": 1, "text_vectorizer": vectorizer, "audio_scaler": audio_scaler,
              "models": models, "calibrators": calibrators, "metadata": metadata}
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    temporary = target / ".model.joblib.tmp"
    joblib.dump(bundle, temporary)
    temporary.replace(target / MODEL_FILENAME)
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--features", help="Omit to fit a text-only baseline")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--strict-script-split", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    bundle = train_models(args.manifest, args.features, args.output, args.strict_script_split, args.seed)
    print(json.dumps({"saved": str(Path(args.output) / MODEL_FILENAME), "heads": bundle["metadata"]["heads"],
                      "warnings": bundle["metadata"]["warnings"]}, indent=2))


if __name__ == "__main__":
    main()
