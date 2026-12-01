"""Compare three regressors on held-out HaessigDB actors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import joblib

from beyondwords.audio import decode_audio
from beyondwords.ml.features import WavLMExtractor
from beyondwords.ml import intensity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Pinned HaessigDB snapshot directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--artifact-dir", type=Path, help="Refit on all selected clips after evaluation")
    parser.add_argument("--per-actor", type=int, help="Optional fixed-seed pilot sample")
    parser.add_argument("--list-files", action="store_true", help="Print required audio paths and exit")
    args = parser.parse_args()
    if args.per_actor is not None and args.per_actor < 2:
        parser.error("--per-actor must be at least 2")
    rating_bytes = (args.dataset / "all_ratings.csv").read_bytes()
    rows = list(csv.DictReader(rating_bytes.decode("utf-8-sig").splitlines()))
    rows = sorted((row for row in rows if row["transcript"].strip()), key=lambda row: row["file_name"])
    if args.per_actor is not None:
        rng = np.random.default_rng(42)
        selected = []
        for actor in sorted({row["actor"] for row in rows}):
            group = [row for row in rows if row["actor"] == actor]
            indices = rng.choice(len(group), min(len(group), args.per_actor), replace=False)
            selected.extend(group[index] for index in sorted(indices))
        rows = selected
    paths = [Path("audio") / row["file_name"] for row in rows]
    if args.list_files:
        print(*paths, sep="\n")
        return

    encoder = WavLMExtractor()
    embeddings = []
    elapsed = []
    for index, path in enumerate(paths):
        audio = decode_audio((args.dataset / path).read_bytes())
        start = perf_counter()
        embeddings.append(encoder.extract(audio.samples, audio.sample_rate))
        elapsed.append((perf_counter() - start) * 1000)
        if (index + 1) % 20 == 0:
            print(f"Encoded {index + 1}/{len(rows)}", flush=True)

    actors = np.asarray([row["actor"] for row in rows])
    transcripts = np.asarray([row["transcript"] for row in rows])
    targets = np.asarray([float(row["frustration"]) for row in rows])
    features = np.stack(embeddings)
    outputs = {name: np.empty_like(targets) for name in ("mean", "text", "audio", "combined")}
    folds = []
    for actor in np.unique(actors):
        test = actors == actor
        train = ~test
        outputs["mean"][test] = targets[train].mean()
        bundle = intensity.fit(transcripts[train], features[train], targets[train])
        for name, prediction in intensity.predict(bundle, transcripts[test], features[test]).items():
            outputs[name][test] = prediction
        normalized = [" ".join(value.casefold().split()) for value in transcripts[train]]
        shared = set(normalized).intersection(" ".join(value.casefold().split()) for value in transcripts[test])
        folds.append({"held_out_actor": actor, "train_clips": int(train.sum()), "test_clips": int(test.sum()),
                      "exact_transcript_overlap": len(shared),
                      "mae": {name: float(np.mean(np.abs(prediction[test] - targets[test])))
                              for name, prediction in outputs.items()}})

    report = {
        "task": "Predict published 1–10 mean perceived frustration intensity",
        "source": "https://doi.org/10.5281/zenodo.18745894",
        "ratings_sha256": hashlib.sha256(rating_bytes).hexdigest(),
        "encoder_revision": encoder.resolved_revision,
        "clips": len(rows),
        "per_actor_cap": args.per_actor,
        "folds": folds,
        "encoder_warm_median_ms": float(np.median(elapsed[1:])),
        "models": {
            name: {"mae": float(np.mean(np.abs(prediction - targets))),
                   "rmse": float(np.sqrt(np.mean((prediction - targets) ** 2)))}
            for name, prediction in outputs.items()
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["clip", "actor", "mean_frustration", *outputs])
        for index, row in enumerate(rows):
            writer.writerow([row["file_name"], row["actor"], targets[index],
                             *(prediction[index] for prediction in outputs.values())])
    if args.artifact_dir:
        args.artifact_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "dataset": "HaessigDB",
            "clips": len(rows),
            "ratings_sha256": report["ratings_sha256"],
            "audio_model_id": encoder.model_id,
            "audio_model_revision": encoder.resolved_revision,
            "feature_dimension": features.shape[1],
        }
        bundle = intensity.fit(transcripts, features, targets, metadata)
        joblib.dump(bundle, args.artifact_dir / intensity.FILENAME)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
