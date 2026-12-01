"""CSV data contract and split checks shared by training and evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

SPLITS = {"train", "validation", "test"}
REQUIRED = {
    "clip_id", "audio_path", "speaker_id", "recording_id", "script_id", "split",
    "transcript", "frustration_rating", "rater_count",
}


def load_manifest(path: str | Path, require_audio: bool = False) -> list[dict[str, Any]]:
    """Read voted labels. Raw, individual ratings belong in annotation_template.csv.

    Paths are relative to the CSV, never to the shell's working directory. An
    empty script_id is allowed for natural speech with no reusable script.
    """
    manifest_path = Path(path).resolve()
    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        records = []
        seen = set()
        for line, row in enumerate(reader, 2):
            item = {k: (v or "").strip() for k, v in row.items() if k is not None}
            if not any(item.values()):
                continue
            for field in ("clip_id", "speaker_id", "recording_id", "split"):
                if not item[field]:
                    raise ValueError(f"Line {line}: {field} must not be empty")
            if item["clip_id"] in seen:
                raise ValueError(f"Line {line}: duplicate clip_id {item['clip_id']!r}")
            seen.add(item["clip_id"])
            if item["split"] not in SPLITS:
                raise ValueError(f"Line {line}: split must be train, validation, or test")
            try:
                rating = float(item["frustration_rating"])
                count = int(item["rater_count"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Line {line}: use a numeric rating and integer rater_count") from exc
            if not math.isfinite(rating) or not 0 <= rating <= 1:
                raise ValueError(f"Line {line}: frustration_rating must be in [0, 1]")
            if count < 1:
                raise ValueError(f"Line {line}: rater_count must be positive")
            item["frustration_rating"] = rating
            item["rater_count"] = count
            item["label"] = int(rating >= 0.5)
            audio_path = item["audio_path"]
            item["clip_path"] = str((manifest_path.parent / audio_path).resolve()) if audio_path else ""
            if require_audio and (not audio_path or not Path(item["clip_path"]).is_file()):
                raise ValueError(f"Line {line}: audio file is missing: {audio_path or '(empty)'}")
            records.append(item)
    if not records:
        raise ValueError("Manifest contains no labeled clips")
    return records


def validate_splits(records: list[dict[str, Any]], strict_scripts: bool = False) -> dict[str, Any]:
    """Reject speaker/recording/path leakage and report prompt overlap.

    Deliberately duplicated words are a useful controlled test, but a claim of
    script generalization needs the optional strict script check as well.
    """
    if not records:
        raise ValueError("Manifest contains no labeled clips")
    overlaps: dict[str, list[str]] = {}
    for field in ("speaker_id", "recording_id", "clip_path", "script_id"):
        owners: dict[str, set[str]] = {}
        for item in records:
            value = str(item.get(field, ""))
            if value:
                owners.setdefault(value, set()).add(str(item["split"]))
        cross = sorted(value for value, splits in owners.items() if len(splits) > 1)
        if cross and (field != "script_id" or strict_scripts):
            raise ValueError(f"Split leakage: {field} crosses splits ({len(cross)} values)")
        if cross:
            overlaps[field] = cross
    return {
        "counts": dict(Counter(str(item["split"]) for item in records)),
        "speaker_counts": {
            split: len({item["speaker_id"] for item in records if item["split"] == split})
            for split in sorted(SPLITS)
        },
        "script_overlap": overlaps.get("script_id", []),
        "strict_script_split": strict_scripts,
    }


def manifest_fingerprint(records: list[dict[str, Any]]) -> str:
    fields = sorted(REQUIRED)
    canonical = [{key: row.get(key) for key in fields} for row in sorted(records, key=lambda x: x["clip_id"])]
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()
