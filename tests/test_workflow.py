"""Tests of annotation and split integrity, independent of pretrained weights."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WorkflowTests(unittest.TestCase):
    def test_primary_metric_uses_paired_speaker_difference(self):
        from beyondwords.ml.evaluate import speaker_bootstrap
        result = speaker_bootstrap([0, 1], {"text": [.5, .5], "combined": [.2, .8]}, ["a", "b"], repetitions=20)
        interval = result["paired_combined_minus_text_soft_target_brier"]
        self.assertAlmostEqual(interval["low"], -.21)
        self.assertAlmostEqual(interval["high"], -.21)

    def test_render_report_escapes_external_metadata(self):
        import json
        module = load_script("render_report")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report = {"evaluation_split": "test", "test_clips": 1, "test_speakers": 1,
                      "models": {"text": {"macro_f1": .5, "reliability_bins": []}},
                      "model_metadata": {"audio_model_id": "<script>bad()</script>"}}
            (root / "r.json").write_text(json.dumps(report))
            module.render(root / "r.json", root / "r.html")
            self.assertNotIn("<script>bad()", (root / "r.html").read_text())
            self.assertIn("&lt;script&gt;", (root / "r.html").read_text())

    def write_csv(self, path, fields, rows):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_votes_are_independent_and_unsure_not_negative(self):
        module = load_script("aggregate_annotations")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_csv(root / "m.csv", ["clip_id"], [{"clip_id": "a"}])
            rows = [{"clip_id": "a", "rater_id": str(i), "frustrated": v} for i, v in enumerate(["1", "1", "0", "unsure"])]
            self.write_csv(root / "a.csv", ["clip_id", "rater_id", "frustrated"], rows)
            result = module.aggregate(root / "m.csv", root / "a.csv", root / "out.csv")
            self.assertEqual(result["written"], 1)
            with (root / "out.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["rater_count"], "3")
            self.assertAlmostEqual(float(row["frustration_rating"]), 2 / 3)
            rows.append(rows[0])
            self.write_csv(root / "a.csv", ["clip_id", "rater_id", "frustrated"], rows)
            with self.assertRaisesRegex(ValueError, "Duplicate rater"):
                module.aggregate(root / "m.csv", root / "a.csv", root / "out.csv")

    def test_speaker_and_augmentation_stay_together(self):
        module = load_script("split_manifest")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [{"speaker_id": f"s{i}", "recording_id": f"r{i}", "clip_id": f"c{i}-{j}"} for i in range(10) for j in range(2)]
            self.write_csv(root / "in.csv", ["speaker_id", "recording_id", "clip_id"], rows)
            module.split_manifest(root / "in.csv", root / "out.csv")
            with (root / "out.csv").open() as f:
                result = list(csv.DictReader(f))
            for i in range(10):
                self.assertEqual(len({r["split"] for r in result if r["speaker_id"] == f"s{i}"}), 1)
            self.assertEqual({r["split"] for r in result}, {"train", "validation", "test"})


if __name__ == "__main__":
    unittest.main()
