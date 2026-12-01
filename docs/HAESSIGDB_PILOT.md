# HaessigDB frustration intensity pilot

HaessigDB contains acted English banking-support speech with crowd-rated mean frustration intensity on a scale from 1 to 10. The pilot asks whether audio improves prediction of that mean. The workbench serves the intensity pilot when its intensity bundle is installed. An installed binary bundle takes precedence. [Dataset paper and archive](https://doi.org/10.5281/zenodo.18745894) · [Data repository](https://huggingface.co/datasets/nwllr/haessigDB)

The pilot randomly selects 20 clips per actor from all rated clips with transcripts using seed 42, without inspecting intensity. Each of four folds holds out one entire actor and all their recordings. TF-IDF, audio scaling and ridge regression are fitted within the training fold. The ridge penalty is fixed at 1 for all modalities. The reference baseline predicts the training mean. MAE and RMSE use intensity points. Exact normalized transcript matches are counted per fold. Topics and script families may recur across actors.

Four held-out actors and 80 acted clips support a technical pilot. Broad speaker generalization and spontaneous conversation remain open. The scores are ordinal rating means, so binary calibration, probability reliability and decision coverage do not apply. Per-actor errors show variation across speakers. With four actors, a population confidence interval would be unreliable.

## Reproduce

From `beyondwords` with `.[ml]` installed and the pinned WavLM encoder cached as described in [verification](VERIFICATION.md):

```bash
dataset=/tmp/bw-haessig/pinned
base=https://huggingface.co/datasets/nwllr/haessigDB/resolve/e9a8f2ac5e7567c627ede2bf1184f544de7dd34e
mkdir -p "$dataset/audio"
curl -fLsS "$base/all_ratings.csv" -o "$dataset/all_ratings.csv"
python scripts/benchmark_intensity.py "$dataset" reports/haessigdb --per-actor 20 --list-files > "$dataset/selection.txt"
while IFS= read -r path; do
  curl -fLsS "$base/$path" -o "$dataset/$path" || exit 1
done < "$dataset/selection.txt"
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python scripts/benchmark_intensity.py "$dataset" reports/haessigdb --per-actor 20
```

Outputs are `reports/haessigdb/evaluation.json` and `reports/haessigdb/predictions.csv`. The timing measures embedding only, after the first clip, excluding audio decode and model fitting.

## Measured results

| Inputs | MAE | RMSE |
| --- | ---: | ---: |
| Training mean | 2.00 | 2.37 |
| Transcript | 1.86 | 2.21 |
| WavLM audio | 1.73 | 2.02 |
| Transcript and audio | 1.71 | 1.99 |

The combined model reduced MAE by 0.15 points relative to text and by 0.03 relative to audio alone. It beat transcript-only on all four held-out actors and audio-only on three. Combined MAE across actors ranged from 1.39 to 1.99 points. No exact normalized transcript or publisher call ID crossed folds in the sampled clips.

The largest combined-model error was `actor3_call_40_sentence_3.wav`. Its human mean was 1.50 and the estimate was 5.60. Another clip from that call was rated 1.75 and estimated at 5.33. Several errors therefore come from the same recording context. The available rating means do not show whether individual raters disagreed.

Median warm WavLM extraction was 151 ms per clip on the Apple M1 CPU with four Torch threads. The estimate covers the sampled recording lengths and excludes decode, transcription, regression and HTTP overhead.


## Serve intensity estimates

From `beyondwords`, use `OMP_NUM_THREADS=4 .venv/bin/beyondwords` and open `http://127.0.0.1:8000`. The CLI uses `cache/huggingface` when that local cache exists and no explicit `HF_HOME` is set. Upload speech and supply the transcript, or leave it blank to use configured AssemblyAI.

The deployable bundle is `artifacts/intensity.joblib`. To reproduce it, add `--artifact-dir artifacts` to the benchmark command after restoring the pinned data and WavLM cache. This refits on all 80 clips after computing the four holdout folds. The reported errors are for the fold models. The JSON response identifies live 1–10 estimates with `score_type: intensity`.
