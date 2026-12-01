"""Synthetic numerical checks only; these are not speech performance results."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from beyondwords.ml.evaluate import classification_metrics, check_test_contamination, evaluate, speaker_bootstrap


class EvaluationTests(unittest.TestCase):
    def test_soft_brier_includes_listener_disagreement_separately(self):
        scores = classification_metrics([0.2, 0.8], [0.3, 0.7])
        self.assertAlmostEqual(scores["soft_target_brier"], 0.01)
        self.assertAlmostEqual(scores["expected_listener_brier"], 0.17)
        self.assertEqual(scores["macro_f1"], 1.0)

    def test_abstention_includes_boundary_probabilities(self):
        scores = classification_metrics([0, 1, 0, 1], [0.35, 0.65, 0.1, 0.9])
        self.assertEqual(scores["abstention"]["review_count"], 2)
        self.assertEqual(scores["abstention"]["coverage"], 0.5)
        self.assertEqual(scores["abstention"]["accepted_accuracy"], 1.0)

    def test_one_class_auc_is_null(self):
        scores = classification_metrics([0, 0], [0.1, 0.2])
        self.assertIsNone(scores["auroc"])
        self.assertIsNone(scores["balanced_accuracy"])

    def test_invalid_probabilities_rejected(self):
        for probabilities in ([float("nan")], [1.1], [-0.1]):
            with self.assertRaises(ValueError):
                classification_metrics([0], probabilities)

    def test_speaker_bootstrap_paired_delta_and_repeatability(self):
        kwargs = dict(
            ratings=[0, 1, 0, 1],
            predictions={"text": [0.8, 0.8, 0.8, 0.8], "combined": [0.1, 0.9, 0.1, 0.9]},
            speaker_ids=["a", "a", "b", "b"], repetitions=20, seed=19,
        )
        scores = speaker_bootstrap(**kwargs)
        self.assertEqual(scores, speaker_bootstrap(**kwargs))
        self.assertGreater(scores["paired_combined_minus_text_macro_f1"]["low"], 0)
        self.assertEqual(scores["models"]["combined"]["macro_f1"]["low"], 1.0)

    def test_bootstrap_withholds_single_speaker_interval(self):
        scores = speaker_bootstrap([0, 1], {"text": [0.1, 0.9]}, ["a", "a"])
        self.assertEqual(scores["models"], {})
        self.assertIn("reason", scores)

    def test_train_or_calibration_speaker_cannot_reappear_in_test(self):
        test = [{"speaker_id": "a", "recording_id": "r3", "clip_id": "x3"}]
        with self.assertRaisesRegex(ValueError, "Test leakage"):
            check_test_contamination(test, {"validation_speaker_ids": ["a"]})

    def test_calibration_recording_cannot_reappear_in_test(self):
        test = [{"speaker_id": "c", "recording_id": "r2", "clip_id": "x3"}]
        with self.assertRaisesRegex(ValueError, "recording_id"):
            check_test_contamination(test, {"validation_recording_ids": ["r2"]})

    def test_strict_script_check_uses_training_metadata(self):
        test = [{"speaker_id": "c", "recording_id": "r3", "clip_id": "x3", "script_id": "same-script"}]
        check_test_contamination(test, {"train_script_ids": ["same-script"]})
        with self.assertRaisesRegex(ValueError, "script_id"):
            check_test_contamination(test, {"train_script_ids": ["same-script"]}, strict_scripts=True)

    def test_audio_hash_cannot_reappear_under_different_ids(self):
        test = [{"speaker_id": "c", "recording_id": "r3", "clip_id": "x3", "clip_path": ""}]
        with self.assertRaisesRegex(ValueError, "audio hash"):
            check_test_contamination(test, {"train_audio_sha256": ["identical"]},
                                     cache_metadata={"audio_sha256": {"x3": "identical"}})

    def test_synthetic_cache_training_and_evaluation_end_to_end(self):
        # These deliberately tiny vectors are software fixtures, never WavLM or
        # measured speech accuracy. They exercise every saved-model interface.
        from beyondwords.ml.features import save_feature_cache
        from beyondwords.ml.train import train_models

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = directory / "manifest.csv"
            fields = ["clip_id", "audio_path", "speaker_id", "recording_id", "script_id", "split",
                      "transcript", "frustration_rating", "rater_count"]
            rows, vectors = [], []
            for split in ("train", "validation", "test"):
                for index in range(4):
                    label = index % 2
                    clip_id = f"{split}-{index}"
                    rows.append({
                        "clip_id": clip_id, "audio_path": "", "speaker_id": f"{split}-speaker-{index // 2}",
                        "recording_id": clip_id, "script_id": f"{split}-script-{index}", "split": split,
                        "transcript": "This is frustrating again" if label else "Everything is pleasant today",
                        "frustration_rating": label, "rater_count": 3,
                    })
                    sign = 1 if label else -1
                    vectors.append([sign, sign * 0.5, sign * -0.3, sign * -0.7])
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            cache = directory / "features.npz"
            save_feature_cache(cache, [row["clip_id"] for row in rows], np.asarray(vectors),
                               {"audio_model_id": "synthetic-for-test-only", "feature_dimension": 4, "pooling": "mean_std"})
            artifacts = directory / "artifacts"
            train_models(manifest, cache, artifacts, strict_script_split=True)
            report = evaluate(manifest, artifacts, directory / "report", features_path=cache,
                              bootstrap=10, strict_script_split=True)
            self.assertEqual(report["test_clips"], 4)
            self.assertEqual(report["test_speakers"], 2)
            self.assertEqual(set(report["models"]), {"text", "audio", "combined"})
            saved = json.loads((directory / "report" / "evaluation.json").read_text())
            self.assertEqual(saved["evaluation_split"], "test")
            self.assertFalse(saved["model_metadata"]["test_used_for_training_or_calibration"])
            with (directory / "report" / "predictions.csv").open(newline="", encoding="utf-8") as handle:
                predictions = list(csv.DictReader(handle))
            self.assertEqual(len(predictions), 4)
            self.assertTrue(all(row["clip_id"].startswith("test-") for row in predictions))
            # Omitting audio must retain the independently fitted text baseline.
            text_only = evaluate(manifest, artifacts, directory / "text-report", bootstrap=0)
            self.assertEqual(set(text_only["models"]), {"text"})


if __name__ == "__main__":
    unittest.main()
