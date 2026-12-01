"""No downloaded weights: numeric fixtures test plumbing, never speech quality."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from beyondwords.ml.dataset import load_manifest, manifest_fingerprint, validate_splits
from beyondwords.ml.features import load_feature_cache, load_waveform, save_feature_cache, validate_cache_records
from beyondwords.ml.inference import Predictor
from beyondwords.ml.train import predict_bundle, train_models


class MLPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.csv"
        self.cache = self.root / "features.npz"
        self.artifacts = self.root / "artifacts"
        self.rows = []
        features = []
        for split_index, split in enumerate(("train", "validation", "test")):
            for index in range(8):
                label = index % 2
                identifier = f"{split}_{index}"
                self.rows.append({"clip_id": identifier, "audio_path": f"audio/{identifier}.wav",
                                  "speaker_id": f"{split}_speaker_{index // 2}", "recording_id": identifier,
                                  "script_id": f"script_{index}", "split": split,
                                  "transcript": f"{'annoyed waiting' if label else 'happy thanks'} phrase {index}",
                                  "frustration_rating": (2 / 3 if label else 1 / 3), "rater_count": 3})
                features.append([float(label), float(index), float(split_index), float(label * 2 - 1)])
        self.write_manifest()
        save_feature_cache(self.cache, [row["clip_id"] for row in self.rows], np.asarray(features),
                           {"audio_model_id": "numeric-test-fixture", "feature_dimension": 4, "pooling": "mean_std"})

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self):
        with self.manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)

    def test_manifest_paths_and_overlap_report(self):
        rows = load_manifest(self.manifest)
        self.assertEqual(rows[0]["clip_path"], str((self.root / "audio/train_0.wav").resolve()))
        report = validate_splits(rows)
        self.assertEqual(report["counts"], {"train": 8, "validation": 8, "test": 8})
        self.assertTrue(report["script_overlap"])
        with self.assertRaisesRegex(ValueError, "script_id"):
            validate_splits(rows, strict_scripts=True)

    def test_rejects_speaker_recording_and_audio_path_leakage(self):
        for field in ("speaker_id", "recording_id", "clip_path"):
            rows = load_manifest(self.manifest)
            rows[8][field] = rows[0][field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                validate_splits(rows)

    def test_rejects_invalid_votes_and_duplicate_ids(self):
        self.rows[0]["frustration_rating"] = "nan"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "frustration_rating"):
            load_manifest(self.manifest)
        self.rows[0]["frustration_rating"] = 0
        self.rows[1]["clip_id"] = self.rows[0]["clip_id"]
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "duplicate clip_id"):
            load_manifest(self.manifest)

    def test_cache_roundtrip_and_no_pickle(self):
        cache, metadata = load_feature_cache(self.cache)
        self.assertEqual(metadata["feature_dimension"], 4)
        self.assertEqual(cache["test_1"].shape, (4,))
        with self.assertRaisesRegex(ValueError, "unique"):
            save_feature_cache(self.cache, ["x", "x"], np.zeros((2, 4)), {})

    def test_per_clip_fingerprints_allow_subsets_and_reject_changed_identity(self):
        rows = load_manifest(self.manifest)
        metadata = {"record_sha256": {row["clip_id"]: manifest_fingerprint([row]) for row in rows}}
        report = validate_cache_records(rows[-2:], metadata)
        self.assertEqual(report["manifest_rows_verified"], 2)
        rows[-1]["speaker_id"] = "a_different_speaker"
        with self.assertRaisesRegex(ValueError, "Manifest changed"):
            validate_cache_records(rows[-2:], metadata)

    def test_unverified_custom_cache_is_reported(self):
        report = validate_cache_records(load_manifest(self.manifest), {})
        self.assertEqual(report["manifest_rows_verified"], 0)
        self.assertEqual(len(report["warnings"]), 2)

    def test_training_excludes_test_and_calibration_excludes_train(self):
        bundle = train_models(self.manifest, self.cache, self.artifacts)
        self.assertEqual(set(bundle["models"]), {"text", "audio", "combined"})
        # Test/validation-only word is never fitted into TFIDF vocabulary.
        self.rows[8]["transcript"] += " validation_secret"
        self.rows[16]["transcript"] += " test_secret"
        self.write_manifest()
        bundle = train_models(self.manifest, self.cache, self.artifacts)
        self.assertNotIn("validation_secret", bundle["text_vectorizer"].vocabulary_)
        self.assertNotIn("test_secret", bundle["text_vectorizer"].vocabulary_)
        self.assertEqual(bundle["audio_scaler"].n_samples_seen_, 8)
        self.assertFalse(bundle["metadata"]["test_used_for_training_or_calibration"])
        self.assertEqual(len(bundle["metadata"]["validation_clip_ids"]), 8)
        outputs = predict_bundle(bundle, ["happy thanks"], np.array([[0, 1, 0, -1]], dtype=float))
        self.assertEqual(set(outputs), {"text", "audio", "combined"})
        self.assertTrue(all(0 <= values[0] <= 1 for values in outputs.values()))
        json.loads((self.artifacts / "metadata.json").read_text())

    def test_single_class_validation_fails_instead_of_fake_calibration(self):
        for row in self.rows:
            if row["split"] == "validation":
                row["frustration_rating"] = 0
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "validation.*both classes"):
            train_models(self.manifest, self.cache, self.artifacts)

    def test_missing_artifacts_never_fabricate_predictions(self):
        predictor = Predictor(self.artifacts)
        self.assertFalse(predictor.ready)
        results = predictor.predict(np.zeros(16000), 16000, "hello")
        self.assertEqual(len(results), 3)
        self.assertTrue(all(not row["available"] and row["probability"] is None for row in results))

    def test_text_only_training_and_runtime(self):
        train_models(self.manifest, None, self.artifacts)
        predictor = Predictor(self.artifacts)
        self.assertTrue(predictor.ready)
        self.assertEqual(predictor.status()["models"], {"text": True, "audio": False, "combined": False})
        outputs = predictor.predict(np.zeros(16000), 16000, "happy thanks")
        self.assertTrue(outputs[0]["available"])
        self.assertFalse(outputs[1]["available"])
        outputs = predictor.predict(np.zeros(16000), 16000, "")
        self.assertTrue(all(not row["available"] for row in outputs))

    def test_wave_pcm_fallback(self):
        path = self.root / "clip.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(np.array([0, 32767, -32768] * 1000, dtype="<i2").tobytes())
        with patch("beyondwords.audio.sf", None):
            samples, rate = load_waveform(path)
        self.assertEqual(rate, 16000)
        self.assertEqual(samples.shape, (3000,))
        self.assertAlmostEqual(float(samples.min()), -1)


if __name__ == "__main__":
    unittest.main()
