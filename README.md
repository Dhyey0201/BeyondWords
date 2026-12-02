# BeyondWords

**Can a model estimate how frustrated a speaker sounds more accurately when it hears the delivery?**

BeyondWords is a speech research demo that compares three models on the same clip. Upload or record speech to see how the transcript, a frozen WavLM encoder, and their combination each estimate **listener-rated frustration intensity on a 1–10 scale**.

[Try the live demo](https://beyondwords.3-21-104-84.sslip.io/) · [Quick start](#quick-start) · [Results](#pilot-results) · [Reproduce the pilot](docs/HAESSIGDB_PILOT.md) · [Deploy](deploy/README.md)

![BeyondWords workbench showing the waveform and three intensity estimates from a real upload](docs/images/workbench.png)

*The screenshot shows live inference on a short speech fixture. The app also includes an explicitly illustrative walkthrough.*

## Pilot results

Held out one of four actors at a time from a fixed sample of **80 human-rated HaessigDB clips**. Each model used the same 60 training clips and 20 held-out clips per fold. Lower error is better. Both metrics are in points on the 1–10 scale.

| Model | Inputs | MAE ↓ | RMSE ↓ |
| --- | --- | ---: | ---: |
| Training mean | Mean intensity of the training clips | 2.00 | 2.37 |
| Transcript | Word and phrase TF-IDF | 1.86 | 2.21 |
| Audio | Frozen WavLM Base Plus, mean/std pooling | 1.73 | 2.02 |
| **Combined** | **Transcript + WavLM** | **1.71** | **1.99** |

The combined model lowered MAE by **0.15 points versus the transcript model** and beat it on all four actors. Its gain over audio alone was **0.03 points**. On one held-out clip, the human mean was 1.50 and the combined model predicted 5.60. These results describe a small sample of acted English support calls. Accuracy on everyday speech remains unmeasured. [Protocol and error analysis](docs/HAESSIGDB_PILOT.md) · [Fold metrics](reports/haessigdb/evaluation.json) · [Per-clip predictions](reports/haessigdb/predictions.csv)

## How it works

```mermaid
flowchart LR
    Clip["Browser upload or recording"] --> Wave["FastAPI decode · mono · 16 kHz"]
    Wave --> Audio["Frozen WavLM · mean/std pooling"]
    Manual["Typed transcript"] --> Text["Word and phrase TF-IDF"]
    Wave -. "Optional AssemblyAI" .-> Text
    Text --> T["Transcript ridge model"]
    Audio --> A["Audio ridge model"]
    Text --> C["Combined ridge model"]
    Audio --> C
    T --> Result["1–10 estimates · JSON export"]
    A --> Result
    C --> Result
```

The regression heads estimate the mean rating a group of listeners might give. The app reports observable expression and makes no assessment of the speaker’s internal state. The original binary listener-vote experiment has a separate protocol and notebook. [Model card](docs/MODEL_CARD.md) · [Dataset card](docs/DATASET_CARD.md) · [Binary experiment](docs/EXPERIMENT.md)

## Quick start

From the repository root on macOS or Linux with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
beyondwords
```

Open **http://127.0.0.1:8000** and select **Explore the walkthrough**. A fresh checkout can show the walkthrough, waveform, playback, and manual-transcript request flow. Install the optional ML dependencies and train the intensity bundle to see live scores.

### Enable the trained intensity models

```bash
python -m pip install -e '.[ml]'
```

Follow the [HaessigDB reproduction guide](docs/HAESSIGDB_PILOT.md) to fetch the fixed speech sample and pinned encoder, run the held-out benchmark, and create `artifacts/intensity.joblib`. Restart the server, upload a short clip, paste its transcript, and click **Analyze my audio**. The three result cards and downloadable JSON show live estimates. The app shows unavailable scores if the bundle or its dependencies are missing.

### Optional automatic transcription

Copy `.env.example` to `.env`, set `ASSEMBLYAI_API_KEY` in that local file, and restart. Leave the transcript field blank to use AssemblyAI. Typed transcripts keep the recording on the BeyondWords server. Automatic transcription sends the clip to AssemblyAI under its account retention settings. BeyondWords does not retain uploads after processing.

## Development and deployment

```bash
python -m pytest -q
node --check web/app.js
```

- **Local Docker** uses `docker compose up --build` after you create `.env`, train the model, and populate `cache/huggingface`. Compose binds to localhost.
- **Public hosting** can use a Hugging Face Docker Space or Caddy on a Linux server. The hosted demo supports automatic transcription and typed transcripts. The public deployment template starts with automatic transcription disabled. [Deployment guide](deploy/README.md)
- **Verification** covers the 48-test suite, a clean wheel install, real WavLM inference, browser upload and export, an actual AssemblyAI request, and Linux ARM64 Docker inference. [Run status](RUN_STATUS.md) · [Reproduce the checks](docs/VERIFICATION.md)

## Credits

Built by **Dhyey Patel**. The pilot uses [HaessigDB](https://doi.org/10.5281/zenodo.18745894) and [Microsoft WavLM Base Plus](https://huggingface.co/microsoft/wavlm-base-plus). The code is distributed under the [MIT License](LICENSE). External recordings and model weights retain their source terms.
