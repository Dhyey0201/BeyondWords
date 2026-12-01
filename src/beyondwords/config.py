"""Environment configuration. API keys remain on the server."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKING_ROOT = PROJECT_ROOT if (PROJECT_ROOT / "pyproject.toml").is_file() else Path.cwd()
DEFAULT_WEB_DIR = PROJECT_ROOT / "web"
if not DEFAULT_WEB_DIR.is_dir():
    DEFAULT_WEB_DIR = Path(sys.prefix) / "share" / "beyondwords" / "web"


@dataclass(frozen=True)
class Settings:
    assemblyai_api_key: str = ""
    assemblyai_model: str = "assemblyai-stt-3-7"
    artifact_dir: Path = WORKING_ROOT / "artifacts"
    web_dir: Path = DEFAULT_WEB_DIR
    max_audio_bytes: int = 20 * 1024 * 1024
    max_audio_seconds: float = 60.0
    provider_timeout_seconds: float = 120.0
    uncertainty_lower: float = 0.35
    uncertainty_upper: float = 0.65

    @classmethod
    def from_env(cls) -> "Settings":
        lower = float(os.getenv("BEYONDWORDS_UNCERTAINTY_LOWER", "0.35"))
        upper = float(os.getenv("BEYONDWORDS_UNCERTAINTY_UPPER", "0.65"))
        if not 0 <= lower < upper <= 1:
            raise ValueError("Uncertainty bounds must satisfy 0 <= lower < upper <= 1")
        timeout = float(os.getenv("BEYONDWORDS_PROVIDER_TIMEOUT", "120"))
        if not 1 <= timeout <= 600:
            raise ValueError("BEYONDWORDS_PROVIDER_TIMEOUT must be between 1 and 600 seconds")
        return cls(
            assemblyai_api_key=os.getenv("ASSEMBLYAI_API_KEY", "").strip(),
            assemblyai_model=os.getenv("ASSEMBLYAI_MODEL", "assemblyai-stt-3-7").strip(),
            artifact_dir=Path(os.getenv("BEYONDWORDS_ARTIFACT_DIR", str(WORKING_ROOT / "artifacts"))).expanduser().resolve(),
            web_dir=Path(os.getenv("BEYONDWORDS_WEB_DIR", str(DEFAULT_WEB_DIR))).expanduser().resolve(),
            provider_timeout_seconds=timeout,
            uncertainty_lower=lower,
            uncertainty_upper=upper,
        )
