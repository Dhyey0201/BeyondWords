"""Local development entry point. Model downloads are always an explicit step."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run BeyondWords locally")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    from dotenv import load_dotenv
    import uvicorn

    load_dotenv(Path.cwd() / ".env")
    local_cache = Path.cwd() / "cache" / "huggingface"
    if (local_cache / "hub").is_dir():
        os.environ.setdefault("HF_HOME", str(local_cache))
    uvicorn.run("beyondwords.api:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
