"""Evaluate a frozen BeyondWords model on an untouched test split.

No training, calibration or threshold selection occurs in this module.  Human
ratings are listener vote fractions, not claims about a speaker's inner state.
Only load joblib bundles you created or otherwise trust: they are Python pickle.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score


def _inputs(ratings: Sequence[float], probabilities: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(ratings, dtype=float)
    probability = np.asarray(probabilities, dtype=float)
    if truth.ndim != 1 or probability.ndim != 1 or truth.shape != probability.shape or not len(truth):
        raise ValueError("Ratings and probabilities must be equally sized, nonempty one-dimensional arrays.")
    if not np.isfinite(truth).all() or not np.isfinite(probability).all():
        raise ValueError("Ratings and probabilities must be finite.")
    if np.any((truth < 0) | (truth > 1)) or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Ratings and probabilities must be between 0 and 1.")
    return truth, probability


def _balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float | None:
    # Reporting a binary balanced score on a one-class sample is misleading.
    if len(np.unique(labels)) < 2:
        return None
    return float(np.mean([np.mean(predictions[labels == label] == label) for label in (0, 1)]))


def classification_metrics(
    ratings: Sequence[float],
    probabilities: Sequence[float],
    *,
    abstain_low: float = 0.35,
    abstain_high: float = 0.65,
    bins: int = 10,
) -> dict[str, Any]:
    """Score binary discrimination, listener-target calibration and abstention.

    ``soft_target_brier`` is mean squared error against the listener vote
    fraction. ``expected_listener_brier`` additionally includes irreducible
    listener disagreement, and is the expected ordinary Brier loss when a
    listener is sampled. Neither assumes subjective labels are objective facts.
    """
    truth, probability = _inputs(ratings, probabilities)
    if not 0 <= abstain_low < abstain_high <= 1:
        raise ValueError("Abstention thresholds must satisfy 0 <= low < high <= 1.")
    if bins < 1:
        raise ValueError("At least one reliability bin is required.")
    labels = (truth >= 0.5).astype(int)
    predictions = (probability >= 0.5).astype(int)
    accepted = (probability < abstain_low) | (probability > abstain_high)
    bin_index = np.minimum((probability * bins).astype(int), bins - 1)
    reliability: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(bins):
        mask = bin_index == index
        count = int(mask.sum())
        mean_probability = float(probability[mask].mean()) if count else None
        mean_rating = float(truth[mask].mean()) if count else None
        if count:
            ece += count / len(truth) * abs(mean_probability - mean_rating)
        reliability.append({
            "lower": index / bins,
            "upper": (index + 1) / bins,
            "count": count,
            "mean_probability": mean_probability,
            "listener_positive_fraction": mean_rating,
        })
    two_classes = len(np.unique(labels)) == 2
    return {
        "n": len(truth),
        "positive_fraction": float(labels.mean()),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "balanced_accuracy": _balanced_accuracy(labels, predictions),
        "auroc": float(roc_auc_score(labels, probability)) if two_classes else None,
        "soft_target_brier": float(np.mean((probability - truth) ** 2)),
        "expected_listener_brier": float(np.mean(truth * (1 - probability) ** 2 + (1 - truth) * probability ** 2)),
        "log_loss": float(log_loss(labels, probability, labels=[0, 1])),
        "soft_target_ece": float(ece),
        "reliability_bins": reliability,
        "abstention": {
            "low": abstain_low,
            "high": abstain_high,
            "coverage": float(accepted.mean()),
            "accepted_count": int(accepted.sum()),
            "review_count": int((~accepted).sum()),
            "accepted_accuracy": float(accuracy_score(labels[accepted], predictions[accepted])) if accepted.any() else None,
        },
    }


def speaker_bootstrap(
    ratings: Sequence[float],
    predictions: Mapping[str, Sequence[float]],
    speaker_ids: Sequence[str],
    *,
    repetitions: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired percentile intervals, resampling speakers rather than clips.

    Every modality receives exactly the same sampled indices. With fewer than
    two test speakers, intervals are withheld rather than implying precision.
    """
    if repetitions < 0:
        raise ValueError("Bootstrap repetitions cannot be negative.")
    truth = np.asarray(ratings, dtype=float)
    speakers = np.asarray(speaker_ids, dtype=str)
    if speakers.ndim != 1 or len(speakers) != len(truth):
        raise ValueError("Each rating needs one speaker ID.")
    probabilities = {name: _inputs(truth, values)[1] for name, values in predictions.items()}
    unique = np.unique(speakers)
    result: dict[str, Any] = {
        "method": "paired speaker-cluster percentile bootstrap",
        "repetitions": repetitions,
        "test_speakers": len(unique),
        "seed": seed,
        "confidence_level": 0.95,
        "models": {},
        "paired_combined_minus_text_macro_f1": None,
        "paired_combined_minus_text_soft_target_brier": None,
    }
    if repetitions == 0 or len(unique) < 2:
        result["reason"] = "Intervals require at least two test speakers and positive repetitions."
        return result
    groups = {speaker: np.flatnonzero(speakers == speaker) for speaker in unique}
    sampled: dict[str, dict[str, list[float]]] = {
        name: {"macro_f1": [], "balanced_accuracy": [], "soft_target_brier": []}
        for name in probabilities
    }
    paired_deltas: list[float] = []
    paired_brier_deltas: list[float] = []
    generator = np.random.default_rng(seed)
    for _ in range(repetitions):
        selected = generator.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([groups[speaker] for speaker in selected])
        labels = (truth[indices] >= 0.5).astype(int)
        scores: dict[str, float] = {}
        for name, probability in probabilities.items():
            predicted_labels = (probability[indices] >= 0.5).astype(int)
            f1 = float(f1_score(labels, predicted_labels, labels=[0, 1], average="macro", zero_division=0))
            scores[name] = f1
            sampled[name]["macro_f1"].append(f1)
            balanced = _balanced_accuracy(labels, predicted_labels)
            if balanced is not None:
                sampled[name]["balanced_accuracy"].append(balanced)
            sampled[name]["soft_target_brier"].append(float(np.mean((probability[indices] - truth[indices]) ** 2)))
        if "combined" in scores and "text" in scores:
            paired_deltas.append(scores["combined"] - scores["text"])
            combined_brier = np.mean((probabilities["combined"][indices] - truth[indices]) ** 2)
            text_brier = np.mean((probabilities["text"][indices] - truth[indices]) ** 2)
            paired_brier_deltas.append(float(combined_brier - text_brier))

    def interval(values: list[float]) -> dict[str, Any] | None:
        if not values:
            return None
        low, high = np.quantile(values, [0.025, 0.975])
        return {"low": float(low), "high": float(high), "valid_resamples": len(values)}

    result["models"] = {
        name: {metric: interval(values) for metric, values in metrics.items()}
        for name, metrics in sampled.items()
    }
    result["paired_combined_minus_text_macro_f1"] = interval(paired_deltas)
    result["paired_combined_minus_text_soft_target_brier"] = interval(paired_brier_deltas)
    result["caution"] = "Intervals from a small or unrepresentative speaker sample do not establish broad generalization."
    return result


def check_test_contamination(
    records: Sequence[dict[str, Any]],
    metadata: Mapping[str, Any],
    *,
    strict_scripts: bool = False,
    cache_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Reject test identities already seen by model fitting or calibration."""
    fields = ["speaker_id", "recording_id", "clip_id"]
    if strict_scripts:
        fields.append("script_id")
    for field in fields:
        plural = {
            "speaker_id": "speaker_ids", "recording_id": "recording_ids",
            "clip_id": "clip_ids", "script_id": "script_ids",
        }[field]
        seen: set[str] = set()
        for prefix in ("train", "validation"):
            seen.update(str(value) for value in metadata.get(f"{prefix}_{plural}", []))
        overlap = {str(record[field]) for record in records if record.get(field)} & seen
        if overlap:
            raise ValueError(f"Test leakage: {field} appears in fitted/calibration data: {', '.join(sorted(overlap)[:5])}")
    if cache_metadata:
        hashes = cache_metadata.get("audio_sha256", {})
        seen_hashes = set(metadata.get("train_audio_sha256", [])) | set(metadata.get("validation_audio_sha256", []))
        for row in records:
            digest = hashes.get(row["clip_id"])
            if digest and digest in seen_hashes:
                raise ValueError(f"Test leakage: identical audio hash appears in fitted/calibration data for clip {row['clip_id']}")
            local = Path(row.get("clip_path", ""))
            if digest and local.is_file() and hashlib.sha256(local.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Audio changed after feature extraction for clip {row['clip_id']}")


def evaluate(
    manifest_path: str | Path,
    artifact_dir: str | Path,
    output_dir: str | Path,
    *,
    features_path: str | Path | None = None,
    bootstrap: int = 200,
    seed: int = 42,
    abstain_low: float = 0.35,
    abstain_high: float = 0.65,
    strict_script_split: bool = False,
) -> dict[str, Any]:
    import joblib

    from beyondwords.ml.dataset import load_manifest, validate_splits
    from beyondwords.ml.features import load_feature_cache, validate_cache_records
    from beyondwords.ml.train import predict_bundle

    records = load_manifest(manifest_path, require_audio=False)
    split_report = validate_splits(records, strict_scripts=strict_script_split)
    test = [row for row in records if row["split"] == "test"]
    if not test:
        raise ValueError("The manifest has no test rows. Reserve untouched speakers for test evaluation.")
    bundle_path = Path(artifact_dir)
    if bundle_path.is_dir():
        bundle_path = bundle_path / "model.joblib"
    bundle = joblib.load(bundle_path)
    metadata = bundle.get("metadata", {})
    check_test_contamination(test, metadata, strict_scripts=strict_script_split)
    audio = None
    provenance: dict[str, Any] = {}
    if features_path:
        cache, cache_metadata = load_feature_cache(features_path)
        check_test_contamination(test, metadata, strict_scripts=strict_script_split, cache_metadata=cache_metadata)
        missing = [row["clip_id"] for row in test if row["clip_id"] not in cache]
        if missing:
            raise ValueError(f"Feature cache is missing test clips: {', '.join(missing[:5])}")
        provenance = validate_cache_records(test, cache_metadata)
        audio = np.stack([cache[row["clip_id"]] for row in test])
        expected_dim = metadata.get("feature_dimension")
        if expected_dim is not None and audio.shape[1] != expected_dim:
            raise ValueError("Feature dimension does not match the trained model.")
        expected_model = metadata.get("audio_model_id")
        actual_model = cache_metadata.get("audio_model_id", cache_metadata.get("model_id"))
        if expected_model and actual_model and expected_model != actual_model:
            raise ValueError("Feature cache encoder does not match the trained model.")
        for key in ("audio_model_revision", "pooling"):
            if metadata.get(key) and cache_metadata.get(key) != metadata[key]:
                raise ValueError(f"Feature cache {key} does not match the trained model.")
    prediction = predict_bundle(bundle, [row["transcript"] for row in test], audio)
    if not prediction:
        raise ValueError("No model can be evaluated with these inputs.")
    ratings = [row["frustration_rating"] for row in test]
    speakers = [row["speaker_id"] for row in test]
    report: dict[str, Any] = {
        "schema_version": 1,
        "task": "listener-perceived expressed frustration",
        "target": "frustration_rating is the fraction of listeners selecting frustration; hard labels use rating >= 0.5",
        "evaluation_split": "test",
        "test_clips": len(test),
        "test_speakers": len(set(speakers)),
        "model_metadata": metadata,
        "split_report": split_report,
        "cache_provenance": provenance,
        "models": {
            name: classification_metrics(ratings, probability, abstain_low=abstain_low, abstain_high=abstain_high)
            for name, probability in prediction.items()
        },
        "bootstrap": speaker_bootstrap(ratings, prediction, speakers, repetitions=bootstrap, seed=seed),
        "notes": [
            "Thresholds must be chosen before inspecting this report; evaluation performs no fitting.",
            "Subjective listener ratings measure perceived expression, not a person's internal emotional state.",
            "Report domain, collection protocol and speaker coverage alongside these results.",
        ] + provenance.get("warnings", []),
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "evaluation.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    columns = ["clip_id", "speaker_id", "recording_id", "script_id", "frustration_rating", "rater_count"]
    columns += [f"{name}_probability" for name in prediction]
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for index, row in enumerate(test):
            values = {key: row[key] for key in columns if key in row}
            values.update({f"{name}_probability": float(probability[index]) for name, probability in prediction.items()})
            writer.writerow(values)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--features", help="WavLM feature cache .npz; omit to evaluate the text baseline only")
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--abstain-low", type=float, default=0.35)
    parser.add_argument("--abstain-high", type=float, default=0.65)
    parser.add_argument("--strict-script-split", action="store_true")
    args = parser.parse_args()
    try:
        report = evaluate(
            args.manifest, args.artifacts, args.output, features_path=args.features,
            bootstrap=args.bootstrap, seed=args.seed,
            abstain_low=args.abstain_low, abstain_high=args.abstain_high,
            strict_script_split=args.strict_script_split,
        )
    except (ValueError, FileNotFoundError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps({"test_clips": report["test_clips"], "models": list(report["models"]), "report": str(Path(args.output) / "evaluation.json")}))


if __name__ == "__main__":
    main()
