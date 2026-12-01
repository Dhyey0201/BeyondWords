"""Stage only the files required for a public Docker Space."""
import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    artifact = root / "artifacts" / "intensity.joblib"
    if not artifact.is_file():
        parser.error("Train artifacts/intensity.joblib before staging the demo.")
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new directory for the staged public files.")
    output.mkdir(parents=True)
    for name in ("src", "web"):
        shutil.copytree(root / name, output / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for name in ("pyproject.toml", "LICENSE"):
        shutil.copy2(root / name, output / name)
    (output / "artifacts").mkdir()
    shutil.copy2(artifact, output / "artifacts")
    shutil.copy2(root / "deploy" / "Space.Dockerfile", output / "Dockerfile")
    shutil.copy2(root / "deploy" / "Space.md", output / "README.md")
    print(output)


if __name__ == "__main__":
    main()
