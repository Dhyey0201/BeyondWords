# Reproduce the verification

Run from the `beyondwords` directory. The [release run status](../RUN_STATUS.md) records the actual results.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,ml]' build playwright
python -m pytest -q
python -m unittest discover -s tests -q
python -m compileall -q src scripts
node --check web/app.js
python -m build
```

## Human speech fixture and encoder

```bash
curl -fLsS https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings/0_jackson_0.wav -o /tmp/bw-speech.wav
shasum -a 256 /tmp/bw-speech.wav
python -c 'from huggingface_hub import snapshot_download; snapshot_download("microsoft/wavlm-base-plus", revision="4c66d4806a428f2e922ccfa1a962776e232d487b", allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"])'
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python scripts/verify_encoder.py /tmp/bw-speech.wav
```

The fixture SHA-256 is `eea86018ce1730baaf7f5dd6ec88c1f727dd90203521a9115b489310a248ea05`. The speech clip comes from the [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset). Use it for engineering checks only.

## Installed package and browser

Start the no-key, no-model wheel installation from an empty working directory so the site must come from installed assets.

```bash
python3.12 -m venv /tmp/bw-wheel-venv
/tmp/bw-wheel-venv/bin/python -m pip install dist/beyondwords_audio-0.1.0-py3-none-any.whl
mkdir -p /tmp/bw-wheel-run
(cd /tmp/bw-wheel-run && /tmp/bw-wheel-venv/bin/beyondwords --port 8765)
```

In another terminal, serve only the exported preview on a different loopback origin.

```bash
python scripts/export_preview.py --output ../BeyondWords_Preview.html
mkdir -p /tmp/bw-preview-site
cp ../BeyondWords_Preview.html /tmp/bw-preview-site/
python -m http.server 8767 --bind 127.0.0.1 --directory /tmp/bw-preview-site
```

With both servers running, use installed Chrome or run `python -m playwright install chromium` and omit `--channel chrome`.

```bash
ffmpeg -y -i /tmp/bw-speech.wav /tmp/bw-browser.mp3
ffmpeg -y -stream_loop 7 -i /tmp/bw-speech.wav -ar 48000 /tmp/bw-mic.wav
python scripts/verify_browser.py --channel chrome --app http://127.0.0.1:8765 \
  --preview http://127.0.0.1:8767/BeyondWords_Preview.html \
  --upload /tmp/bw-browser.mp3 --microphone-wav /tmp/bw-mic.wav
```

The browser checks permission denial, then supplies a Web Audio stream to the real MediaRecorder and WAV conversion code. This avoids dependence on the host microphone and OS permissions. The provider failure is injected at the browser boundary. The manual request uses the local API.

## Docker

With `artifacts/intensity.joblib` installed, place the pinned encoder under `cache/huggingface`. To download it there, set `HF_HOME="$PWD/cache/huggingface"` when running the encoder download command above. Compose mounts the cache and artifacts and installs CPU Torch by default. Leave the transcript set in the smoke test to avoid an external transcription.

```bash
[ -f .env ] || cp .env.example .env
docker compose build
docker compose up -d
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS http://127.0.0.1:8000/app.js -o /tmp/bw-container-app.js
curl -fsS -X POST http://127.0.0.1:8000/api/analyze \
  -F 'file=@/tmp/bw-speech.wav' -F 'transcript=Zero.' |
  python -c 'import json,sys; r=json.load(sys.stdin); assert r["score_type"]=="intensity"; assert len(r["predictions"])==3 and all(p["available"] and 1<=p["intensity"]<=10 for p in r["predictions"]); print({p["id"]:p["intensity"] for p in r["predictions"]})'
docker compose down
```
