"""Assign each speaker to exactly one partition; no audio or labels are generated."""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path


def split_manifest(source, destination, seed=42, validation_fraction=0.2, test_fraction=0.2):
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError("Fractions must be positive and leave a training partition")
    with open(source, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, rows = list(reader.fieldnames or []), list(reader)
    if not {"speaker_id", "recording_id"}.issubset(fields):
        raise ValueError("Manifest needs speaker_id and recording_id")
    speakers = sorted({r["speaker_id"].strip() for r in rows})
    if "" in speakers or len(speakers) < 5:
        raise ValueError("Need at least five nonempty speaker IDs; 15–20+ is recommended for a pilot")
    recording_speakers = {}
    for row in rows:
        speaker, recording = row["speaker_id"].strip(), row["recording_id"].strip()
        if not recording:
            raise ValueError("recording_id cannot be blank")
        if recording in recording_speakers and recording_speakers[recording] != speaker:
            raise ValueError("A recording has multiple speakers. Segment single-speaker clips before using this splitter")
        recording_speakers[recording] = speaker
    random.Random(seed).shuffle(speakers)
    n_test = max(1, round(len(speakers) * test_fraction))
    n_val = max(1, round(len(speakers) * validation_fraction))
    if n_test + n_val >= len(speakers):
        raise ValueError("Too few speakers for requested split sizes")
    assignment = {s: "test" if i < n_test else "validation" if i < n_test + n_val else "train" for i, s in enumerate(speakers)}
    if "split" not in fields:
        fields.append("split")
    for row in rows:
        row["split"] = assignment[row["speaker_id"].strip()]
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return {"seed": seed, "speakers": dict(Counter(assignment.values())), "clips": dict(Counter(r["split"] for r in rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if Path(args.manifest).resolve().parent != Path(args.output).resolve().parent:
        parser.error("Output must share input directory to preserve relative audio paths")
    try:
        print(split_manifest(args.manifest, args.output, args.seed, args.validation_fraction, args.test_fraction))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
