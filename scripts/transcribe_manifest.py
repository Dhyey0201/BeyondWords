"""Populate transcript fields through AssemblyAI. This never creates emotion labels."""
import argparse
import asyncio
import csv
import os
from pathlib import Path

from beyondwords.assemblyai import AssemblyAIClient
from beyondwords.audio import decode_audio


async def transcribe(args):
    from dotenv import load_dotenv
    load_dotenv()
    key = os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set ASSEMBLYAI_API_KEY before requesting paid transcription")
    source = Path(args.manifest).resolve()
    destination = Path(args.output).resolve()
    if source.parent != destination.parent:
        raise ValueError("Keep output in the manifest directory to preserve relative audio paths")
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields, rows = list(reader.fieldnames or []), list(reader)
    if not {"clip_id", "audio_path"}.issubset(fields):
        raise ValueError("Manifest needs clip_id and audio_path columns")
    if "transcript" not in fields:
        fields.append("transcript")
    provider = AssemblyAIClient(key, os.getenv("ASSEMBLYAI_MODEL", "assemblyai-stt-3-7"))
    count = 0
    for row in rows:
        if row.get("transcript", "").strip() and not args.overwrite:
            continue
        if args.limit and count >= args.limit:
            break
        path = (source.parent / row["audio_path"]).resolve()
        if path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError(f"Clip exceeds 20 MB: {row['clip_id']}")
        audio = decode_audio(path.read_bytes())
        result = await provider.transcribe(audio.to_wav())
        row["transcript"] = result.text
        count += 1
        # Checkpoint after every paid response; interruption does not lose completed work.
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(destination)
        print(f"Transcribed {row['clip_id']} ({count} completed)", flush=True)
    if count == 0:
        print("No requests made; transcripts already present or manifest empty.")
    else:
        print(f"Saved {destination}. Provider retention settings apply to uploaded audio.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0, help="Maximum new paid requests; zero processes all missing transcripts")
    parser.add_argument("--overwrite", action="store_true", help="Also replace existing transcript fields")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit cannot be negative")
    try:
        asyncio.run(transcribe(args))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Transcription stopped: {exc}\n")


if __name__ == "__main__":
    main()
