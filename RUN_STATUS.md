# BeyondWords release run status

December 1, 2026. Local technical demonstration on macOS 26.5.2, Apple M1, Python 3.12.13.

## Start

From the `beyondwords` directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,ml]'
[ -f .env ] || cp .env.example .env
beyondwords
```

Open `http://127.0.0.1:8000`. Use the walkthrough or upload a short speech clip and supply its transcript. The separate `../BeyondWords_Preview.html` runs the walkthrough and audio preview locally in a browser. Use [verification commands](docs/VERIFICATION.md) to reproduce these checks.

## Changes delivered

- Pinned Microsoft WavLM Base Plus to revision `4c66d4806a428f2e922ccfa1a962776e232d487b`. Training feature extraction now uses the live decoder, including its 16 kHz resampling, clipping and input limits. Regenerate older feature caches before a new experiment. PyTorch 2.6 or newer is required to load the official PyTorch checkpoint with Transformers.
- Corrected a manifest test that compared unresolved and canonical macOS temporary paths.
- Regenerated the offline preview with a Content Security Policy that denies outbound connections and form submission.
- Added repeatable encoder and Playwright checks, updated the training notebook and model/dataset cards, and prepared a [demo storyboard](docs/DEMO_STORYBOARD.md) and [LinkedIn draft](docs/LINKEDIN_LAUNCH.md).

## Verified

- **Python and JavaScript.** Both `python -m pytest -q` and `python -m unittest discover -s tests -q` passed all 48 tests after the path assertion fix. `pip check`, `python -m compileall -q src scripts`, `node --check web/app.js`, and notebook code-cell compilation also passed. Tests use in-memory signals, mock provider responses and numerical feature fixtures. Starlette emitted a deprecation warning for its test client's HTTPX compatibility path.
- **Real encoder.** `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python scripts/verify_encoder.py /tmp/bw-speech.wav` loaded pinned Microsoft weights from a temporary cache. The 0.6435 s human speech clip decoded from 8 kHz to 16 kHz. The 1,536-value embedding was finite, matched independently calculated frame mean/std pooling, and had a maximum absolute difference of 0.0 between training and API preprocessing paths. One measured run took 2,594.0 ms for lazy initialization and cached weight loading and 3,431.5 ms for a repeated embedding on the Apple M1 CPU with four Torch threads, Torch 2.15.0, and Transformers 4.57.6. Those timings exclude transcription and classification. PyTorch emitted a deprecation warning for the attention mask types used by the encoder. The temporary weights were removed after verification to recover host disk space. [Pinned encoder files](https://huggingface.co/microsoft/wavlm-base-plus/tree/4c66d4806a428f2e922ccfa1a962776e232d487b)
- **Package.** `python -m build` created a wheel and source distribution. A second Python 3.12 environment installed the wheel and started its CLI outside the checkout. `GET /api/health` returned 200. The wheel contains HTML, CSS and JavaScript, verified byte-for-byte against the source. A manual transcript request returned HTTP 200 and three unavailable prediction entries. Wheel SHA-256 is `4c04f8a75317225c1f5e47a27f0df9a8344fced810b26ef55db94966f332f4c2`.

- **Real browser.** `scripts/verify_browser.py` passed in Chromium 158.0.8127.88 against the clean wheel installation. It covered desktop and 390 px layouts, a declined microphone request, recording start/stop using a supplied Web Audio stream with real MediaRecorder, MP3 upload and multipart PCM WAV conversion, waveform and playback, loading and injected HTTP 502, the real missing-key response and manual-transcript success, unavailable model outputs, JSON download and reset. The standalone preview made no application HTTP requests after the document loaded. Its CSP also blocked an explicit test fetch. Chromium separately looked up the site's favicon without audio. Physical microphone capture and mobile hardware were outside this test.

## Data and provider dependencies

- **Training and evaluation are pending data.** The workspace had example schemas and empty artifact directories. A short spoken-digit clip was downloaded for engineering checks. The notebook code compiles and its data-dependent cells await a labeled manifest. Task checkpoints, genuine predicted probabilities, held-out metrics, classifier latency, and reviewed classifier failure examples remain pending. USC IEMOCAP is a licensed-access candidate with native frustration annotations and a different rating protocol. See the [dataset card](docs/DATASET_CARD.md) and [collection workflow](docs/ANNOTATION_GUIDE.md).
- **Initial AssemblyAI check.** The first verification pass used mocked responses. See the live follow-up below. The model ID, endpoint and request parameters were checked against the provider's API reference. [AssemblyAI transcription API](https://www.assemblyai.com/docs/pre-recorded-audio/api-reference/transcripts/submit)

## Docker

`docker compose --env-file .env.example build` pulled the base image, installed system and Python dependencies, and built the application wheel in the image. Docker Desktop failed during image export with an input/output error creating a temporary mount under `/var/lib/desktop-containerd/daemon/tmpmounts`. The host also reported `ENOSPC` during concurrent local checks. A follow-up `docker ps` timed out after 15 seconds. Container startup and HTTP verification passed on a later retry. See the Docker retry below.

### Follow-up checks

The workspace still contains only the training schemas, and the AssemblyAI key remains unset. The dataset card records three more candidate sources and how their annotation protocols differ. The annotation guide now includes a six-clip practice round with a plain-text handoff. A subsequent `docker info` timed out after 12 seconds. Automatic approval review rejected a Docker Desktop restart because it could interrupt other containers. A restart requires explicit permission for that interruption.

## HaessigDB intensity pilot

Completed a separate real-data comparison on 80 human-rated speech clips from four actors. Each actor was held out in turn. Transcript, WavLM audio and combined models obtained MAE of 1.86, 1.73 and 1.71 points respectively on the 1–10 rating scale. The binary model and live probability UI still require binary listener votes. See the [method, reproduction commands and error examples](docs/HAESSIGDB_PILOT.md).

## Live AssemblyAI follow-up

Verified one live transcription through the real FastAPI `POST /api/analyze` handler using the local `.env` key, an in-process ASGI HTTP client, and a seven-second excerpt of AssemblyAI's published wildfire sample. With no manual transcript, the endpoint returned HTTP 200, source `assemblyai`, model `assemblyai-stt-3-7`, and 16 words. The provider stage took 3,901 ms, including upload, submission, and polling. The three binary prediction heads remained unavailable. [AssemblyAI sample and quickstart](https://www.assemblyai.com/docs/pre-recorded-audio/getting-started/transcribe-an-audio-file)

## Live intensity workbench

Refit all three ridge heads on the 80 pinned HaessigDB pilot clips and installed `artifacts/intensity.joblib`. The app serves 1–10 intensity and exports numeric scores in the JSON response. The pinned WavLM weights are cached under `cache/huggingface`. Chrome verified actual upload, three score cards, manual transcript handling, JSON export, and reset at 390 px. The public spoken-digit fixture returned live estimates of 4.82 from text, 3.78 from audio and 3.71 combined. Those fixture values confirm integration. The independent actor-held-out comparison is documented in the [pilot report](docs/HAESSIGDB_PILOT.md). All 48 Python tests passed.

### Docker intensity configuration

Compose now requests a CPU ML build and mounts the encoder cache and model bundle read-only so the container can serve all three intensity heads. `docker compose config --quiet` validated this configuration. The Docker daemon still timed out on `docker info` after 12 seconds. The updated image build and three-score smoke test passed after runtime recovery.

### Docker retry

Docker Desktop 29.0.1 responded. `docker compose build` completed for Linux ARM64 with CPU Torch 2.15.0. Image manifest digest: `sha256:b0c70022b17479b6a9299f7d730fb4f16bdfa8a0f515a70bb50b5162145f0ec0`.

A temporary Compose container bound to `127.0.0.1:18774` served the frontend, JavaScript, and ready health status. A multipart `POST /api/analyze` with the public spoken-digit fixture and manual transcript returned HTTP 200 and all three intensity scores: text **4.82**, audio **3.85**, and combined **3.77**. The first request took 8.58 seconds including encoder initialization. The provider key was disabled for the container smoke test. The test container was stopped afterward.

## Public HTTPS deployment preparation

Added a Caddy Compose override, upload cap, and analysis concurrency limit. The public override publishes only Caddy and clears the AssemblyAI key. A loopback-only HTTPS test with Caddy's local certificate verified same-origin multipart uploads, all three intensity scores, and disabled AssemblyAI. An oversized request returned HTTP 413. Public DNS, certificate issuance, and externally reachable startup await a server and hostname. See [public deployment](deploy/README.md).

### Hosted deployment attempt

Hugging Face authenticated the deployment account, then rejected creation of the public `Dhyey02/BeyondWords` Docker Space with HTTP 402. The provider requires a paid plan to create a CPU Basic Docker Space. No Space or public app URL was created. [Hugging Face account requirements](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces)

## Public AWS Lightsail deployment

Deployed BeyondWords on Ubuntu 24.04 with Docker and Caddy. Chrome loaded the public HTTPS site with normal certificate verification at both 1280 and 390 pixels. Each browser test uploaded a public human-speech fixture, supplied a manual transcript, checked all three live intensity cards, and matched the downloaded JSON to the API response. Warm inference for the fixture took about 0.19 seconds on the instance. Public AssemblyAI calls were disabled during the initial deployment check. Let's Encrypt issued the IP-address certificate through Caddy. [Public BeyondWords demo](https://3.21.104.84/)

### Public transcription enabled

Enabled AssemblyAI on the deployed Lightsail instance using its server-side environment file. Chrome submitted a seven-second public sample with an empty transcript. The API returned a 16-word AssemblyAI transcript and all three intensity scores. The provider stage took 2.95 seconds. [Public BeyondWords demo](https://3.21.104.84/)

### Shareable hostname

Caddy now also serves `beyondwords.3-21-104-84.sslip.io`. The free sslip.io DNS service resolves the hostname to the Lightsail IP. Verified trusted HTTPS, the app homepage, transcription configuration, and a same-origin speech upload returning all three intensity scores. The IP URL still responds. LinkedIn's outbound redirect remains unverified. [BeyondWords demo](https://beyondwords.3-21-104-84.sslip.io/)

### CloudFront public entry point

Verified the complete CloudFront path in Chrome after configuring the HTTPS origin, viewer Host exclusion, and the WAF body-size rule override. A seven-second public clip succeeded with a supplied transcript and with AssemblyAI. Chrome displayed all three live scores and the downloaded JSON matched the API response. The CloudFront URL is the preferred link for sharing. LinkedIn's redirect from the actual post remains unverified. [BeyondWords demo](https://d1c32i6jlusjdr.cloudfront.net/)
