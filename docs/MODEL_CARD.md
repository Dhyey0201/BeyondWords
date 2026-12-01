# BeyondWords model card

**Release status:** implementation only; task-specific weights and measured results pending.

**Task:** one binary perception question: whether a speaker sounds frustrated to listeners. Not a general audio question-answering model, mental-health assessment, or verification of internal emotional state.

**Initial scope:** short English single-speaker recordings, at most 60 seconds. Natural-conversation generalization remains to be measured.

**Architecture:** frozen `microsoft/wavlm-base-plus` representations with mean/std pooling; TF-IDF transcript features; separate transcript, audio, and concatenated classifiers; validation-only sigmoid calibration. Original encoder license and attribution remain applicable.

**Supervision:** human listener vote fractions, with majority labels for classifier training. No labels have been supplied or fabricated for this release.

**Evaluation:** speaker/recording-disjoint holdout, optional script-disjoint experiment, classification metrics, calibration metrics against majority labels and listener fractions, selective prediction analysis, and speaker bootstrap confidence intervals. See `EXPERIMENT.md`.

**Known limitations:** perceived expression is subjective; scripted acting may not transfer to natural conversation; microphones/noise can shift predictions; an English pretrained encoder does not establish multilingual accuracy; calibrated probabilities can become unreliable under domain shift; a small pilot cannot establish broad fairness or deployment readiness.

**Operating policy:** default review thresholds are a demonstration setting. Select operating points on validation data for the intended use. Neither an available score nor a calibrated flag guarantees an appropriate automated decision.

**Provenance:** training saves manifest fingerprints, feature metadata, split summaries, classifier configuration, and calibration status. Use only trusted local joblib artifacts.

**Results table:** pending collection and evaluation. The UI's illustrative walkthrough is not evidence of model quality.

**Encoder reproducibility.** The default WavLM encoder is pinned to `4c66d4806a428f2e922ccfa1a962776e232d487b`. Feature extraction and the API use the same audio decoder, mono downmix, 16 kHz resampling, and clipping. Browser recordings and uploads can pass through an additional browser codec and WAV conversion before reaching the API. See the release run status for the encoder check and its timing scope.

## Live intensity pilot

The workspace also contains a deployable HaessigDB regression bundle trained on 80 clips from four actors. It estimates the mean perceived frustration intensity on a 1–10 scale. The three heads use fixed-penalty ridge regression. See the [pilot evaluation and startup commands](HAESSIGDB_PILOT.md) for held-out scores, scope and reproduction.
