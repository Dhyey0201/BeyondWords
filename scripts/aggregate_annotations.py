"""Aggregate independent listener votes. Never infer frustration from emotion labels."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def aggregate(manifest_path, annotations_path, output_path, min_raters=3):
    if min_raters < 1:
        raise ValueError("min_raters must be positive")
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, rows = list(reader.fieldnames or []), list(reader)
    if "clip_id" not in fields or not rows:
        raise ValueError("Manifest must contain clip_id and at least one row")
    ids = [row["clip_id"].strip() for row in rows]
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("Manifest clip_id values must be nonempty and unique")
    votes = defaultdict(dict)
    with open(annotations_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"clip_id", "rater_id", "frustrated"}.issubset(reader.fieldnames or []):
            raise ValueError("Annotations need clip_id,rater_id,frustrated")
        for number, row in enumerate(reader, 2):
            clip, rater, value = (row[key].strip() for key in ["clip_id", "rater_id", "frustrated"])
            value = value.lower()
            if clip not in ids:
                raise ValueError(f"Unknown clip at annotation row {number}: {clip}")
            if not rater or value not in {"0", "1", "unsure"}:
                raise ValueError(f"Invalid rater/vote at annotation row {number}")
            if rater in votes[clip]:
                raise ValueError(f"Duplicate rater {rater} for {clip}; resolve it before aggregation")
            votes[clip][rater] = value
    for field in ["frustration_rating", "rater_count"]:
        if field not in fields:
            fields.append(field)
    output, omitted = [], []
    for row in rows:
        values = [int(v) for v in votes[row["clip_id"]].values() if v != "unsure"]
        # Exact ties do not provide a majority label. Keep the raw votes for analysis.
        if len(values) < min_raters or sum(values) * 2 == len(values):
            omitted.append(row["clip_id"])
            continue
        row["frustration_rating"] = f"{sum(values) / len(values):.8f}"
        row["rater_count"] = str(len(values))
        output.append(row)
    if not output:
        raise ValueError("No clips have enough decisive ratings; no output written")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    return {"written": len(output), "omitted": omitted, "min_decisive_raters": min_raters}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True, help="Keep in the manifest's directory to preserve relative audio paths")
    parser.add_argument("--min-raters", type=int, default=3)
    args = parser.parse_args()
    if Path(args.manifest).resolve().parent != Path(args.output).resolve().parent:
        parser.error("Output must share the input manifest directory so relative audio paths remain valid")
    try:
        print(aggregate(args.manifest, args.annotations, args.output, args.min_raters))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
