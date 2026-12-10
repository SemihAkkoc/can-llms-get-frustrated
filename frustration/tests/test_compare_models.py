"""Comparison exports preserve estimands and distinguish missing/empty results."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import compare_models as C


class ComparisonTests(unittest.TestCase):
    def test_absent_model_is_pending_with_null_estimates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = C.build_export(root / "results", root / "runs", ["test/missing"])
            self.assertTrue(report["rows"])
            self.assertTrue(all(r["status"] == "pending" and r["value"] is None for r in report["rows"]))
            self.assertEqual(report["status_counts"]["invalid_source"], 0)

    def test_e1_fixed_layer_and_interval_parse_without_changing_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "results" / "fixture"
            model.mkdir(parents=True)
            path = model / "e1_summary.json"
            data = {"fixed_layer": 14, "chat_last": {"fixed": {"layer": 14,
                    "row": {"v2_cv/auc_v2_impl": .9}, "ci": {"v2_cv": {"auc_v2_impl": [.9, .8, .99]}}}}}
            path.write_text(json.dumps(data))
            before = path.read_bytes()
            report = C.build_export(root / "results", root / "runs", ["test/fixture"])
            row = next(r for r in report["rows"] if r["metric_id"] == "synthetic_e1_hard_cv_l14")
            self.assertEqual((row["status"], row["value"], row["ci_lo"], row["ci_hi"]), ("available", .9, .8, .99))
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(row["source_sha256"])
            data["fixed_layer"] = 20
            path.write_text(json.dumps(data))
            report = C.build_export(root / "results", root / "runs", ["test/fixture"])
            row = next(r for r in report["rows"] if r["metric_id"] == "synthetic_e1_hard_cv_l14")
            self.assertEqual(row["status"], "invalid_source")
            self.assertIsNone(row["value"])

    def test_csv_selection_keeps_requested_layer_and_semantic_setting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.csv"
            path.write_text('setting,layer,probe,probe_ci\ntransfer,14,0.7,"[0.6, 0.8]"\ncv,14,0.99,"[0.98, 1.0]"\ntransfer,24,0.9,"[0.85, 0.95]"\n')
            row = C.Sources().csv_row(path, setting="transfer", layer=14)
            self.assertEqual(C.point(row["probe"], row["probe_ci"]), dict(value=.7, ci_lo=.6, ci_hi=.8))
            with self.assertRaises(C.InvalidSource):
                C.Sources().csv_row(path, layer=14)
            with self.assertRaises(C.InvalidSource):
                C.interval("[0.1, 0.2, 0.3]")

    def test_empty_eligible_contrast_is_not_pending_or_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            path.write_text(json.dumps({"coherent_only_contrasts": {"contrast": {
                "mean": None, "ci95": None, "n": 0, "n_available": 8, "n_excluded": 8}}}))
            row = C.contrast_value(C.Sources(), path, "contrast", True)
            self.assertEqual(row["status"], "no_eligible_units")
            self.assertIsNone(row["value"])
            self.assertEqual((row["n"], row["n_available"], row["n_excluded"]), (0, 8, 8))

    def test_unfinished_stage_does_not_expose_stale_existing_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, runs = root / "results" / "fixture", root / "runs"
            model.mkdir(parents=True)
            runs.mkdir()
            (model / "e1_summary.json").write_text("{}")
            (runs / "fixture.json").write_text(json.dumps({"status": "running", "stages": {
                "synthetic_e1": {"status": "running"}}}))
            report = C.build_export(root / "results", runs, ["test/fixture"])
            row = next(r for r in report["rows"] if r["metric_id"] == "synthetic_e1_hard_cv_l14")
            self.assertEqual(row["status"], "pending")
            self.assertIsNone(row["source_sha256"])

    def test_anchored_steering_settings_are_checked_before_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            review = root / "ta_feedback_generation_eval"
            review.mkdir()
            (review / "metadata.json").write_text(json.dumps({"complete": True, "rubric_version": "frustration-rubric-v2"}))
            key = "E4|frustration|team_fr_exp-unsteered"
            path = review / "automated_summary.json"
            path.write_text(json.dumps({"rubric_version": "frustration-rubric-v2", "contrasts": {
                key: {"mean": .2, "ci95": [-.1, .3], "n": 8}}}))
            steering = root / "team2_e4b_summary.json"
            steering.write_text(json.dumps({"layer": 14, "alpha": 2}))
            with self.assertRaises(C.InvalidSource):
                C.anchored_contrast(C.Sources(), path, key, False)
            steering.write_text(json.dumps({"layer": 14, "alpha": 1}))
            result = C.anchored_contrast(C.Sources(), path, key, False)
            self.assertEqual(result["value"], .2)


if __name__ == "__main__":
    unittest.main()
