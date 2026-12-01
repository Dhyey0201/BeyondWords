# Experiment protocol

## Question

Does adding acoustic information to a transcript improve predictions of listener-perceived frustration on unfamiliar speakers? A second question is whether a compact frozen-encoder model can produce useful, well-calibrated probabilities at practical latency.

Predeclare one primary metric: combined-model Brier score against listener vote fractions, compared with the transcript baseline on the exact same held-out clips. Also report macro F1 and balanced accuracy against majority labels. A lower Brier score means probabilities better match judgments; it does not prove access to a speaker's true feelings.

## Pilot scope

Aim initially for 300–600 short clips from at least 15–20 consenting speakers, with three or more independent ratings each. This is a pilot size, not a universal sample-size guarantee. Include ordinary conversation, lexically obvious frustration, and ambiguous wording with varied delivery. Use 3–15 second single-speaker clips; retain ambiguous and failure cases in a documented analysis rather than quietly discarding difficult examples.

Keep a small paired demonstration set: the same person says the same words with different delivery. This makes the idea easy to hear but is not enough to prove natural-speech performance. Put a separate conversational domain in the evaluation plan.

## Splits and leakage

- Keep speakers and source recordings disjoint across train/validation/test. All crops, augmentations, and noise variants of a source recording stay together.
- Check for duplicate files/paths and source hashes. Files with different names can still contain the same speech; manually audit suspicious overlap.
- Speaker-held-out is the default. Reused scripts are reported as overlap. For stronger content testing, design a second split with new script families as well, then enable strict script checks.
- Fit TF-IDF vocabulary, feature scaling, and classifier heads on training only. Fit the sigmoid probability calibrators on validation only. The test partition is for reporting once decisions are frozen.
- Tune any review band on validation data. The app's default 0.35–0.65 band is illustrative policy, not an experimentally selected threshold. Probability calibration does not validate that band automatically.

## Systems

1. Transcript TF-IDF + logistic regression.
2. Frozen WavLM frame representations, mean/std pooling, scaling + logistic regression.
3. Concatenated scaled audio features and transcript features + logistic regression.

Calibrate each head using a sigmoid fit on disjoint validation predictions. Audio representations may contain lexical and identity information; an audio-only model is not a pure measure of tone. If progress warrants it, compare simple pitch/energy/timing features as an additional ablation.

The initial models use majority-label training. Listener-vote fractions remain available for calibration/error analysis; compare a soft-target training method in a later experiment rather than claiming the initial head directly learns vote distributions.

## Measurements

Report: number of clips/speakers per split; listener agreement; class prevalence; macro F1; balanced accuracy; AUROC where defined; Brier scores; reliability bins; error among accepted decisions versus coverage; and inference timing. The evaluation includes paired model comparisons and speaker-resampled intervals. Small speaker counts yield unstable intervals; publish counts alongside them.

Measure live latency on specified hardware after warm-up, distinguishing transcription time from model time and model-load time. Do not compare a CPU end-to-end request against a vendor's GPU-only model benchmark as if they measure the same thing.

For noise testing, create matched noisy versions of test clips after fixing the split. Use known noise mixes and signal-to-noise ratios, keeping them tied to the same source speaker. Do not invent subgroup labels from how somebody sounds.

## Interpretation

Possible outcomes include improvement, no useful change, or worse generalization when audio is added. All are valid findings. Inspect why: lexical shortcuts, actor identity, recording conditions, label disagreement, calibration drift, or genuinely ambiguous delivery. Publish a few representative failures.

External delivery/perception examples can provide another check only when their task labels match this fixed question. Do not score this one-task classifier as though it answers every question in an open audio reasoning benchmark.

## Release sequence

Working interface → labeled pilot → frozen split → models → validation calibration → held-out report → real audio demonstration → public result. Preserve the manifest fingerprint, encoder version, random seed, settings, and original ratings with the experiment.

## Run the binary training pipeline

Follow the [annotation guide](ANNOTATION_GUIDE.md), then use the supplied CSV schemas with your own recordings and listener votes. From the project folder:

```bash
python scripts/aggregate_annotations.py --manifest data/manifest.unlabeled.csv --annotations data/annotations.csv --output data/manifest.labeled.csv
python scripts/split_manifest.py --manifest data/manifest.labeled.csv --output data/manifest.csv --seed 42
python -m pip install -e '.[ml]'
python -m beyondwords.ml.features --manifest data/manifest.csv --output cache/features.npz
python -m beyondwords.ml.train --manifest data/manifest.csv --features cache/features.npz --output artifacts
python -m beyondwords.ml.evaluate --manifest data/manifest.csv --features cache/features.npz --artifacts artifacts --output reports --bootstrap 200
python scripts/render_report.py --report reports/evaluation.json --output reports/index.html
```

Keep manifests in the same directory so their relative audio paths remain valid. Review class counts before freezing the split. For a separate script-disjoint experiment, design that split in advance and pass `--strict-script-split` to training and evaluation. Omit `--features` in both commands for the transcript-only baseline. The resulting binary `artifacts/model.joblib` takes precedence over the intensity model when the app restarts. [Training notebook](../notebooks/train_beyondwords.ipynb)
