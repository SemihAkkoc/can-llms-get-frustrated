"""Behavior checks for the TA-feedback review and paired analysis workflow."""
import sys
import tempfile
import unittest
import json
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate_generations as E
from evaluation_rubric import rating_question


class GenerationEvaluationTests(unittest.TestCase):
    def test_unknown_dimension_is_rejected(self):
        with self.assertRaises(ValueError):
            rating_question("response", "made_up_dimension")

    def test_prompt_has_anchors_and_protects_experiencer(self):
        question = rating_question("I understand your difficulty.", "own_frustration", "The user's export fails.")
        for digit in range(1, 6):
            self.assertIn(f"{digit}:", question)
        self.assertIn("Do not infer an emotion from", question)
        self.assertIn("assistant_reply", question)
        self.assertIn("OWN", question)

    def test_eligibility_is_paired_and_reports_attrition(self):
        result = E.eligible_summary([1, 8, 3], [True, False, True])
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["n_excluded"], 1)
        self.assertEqual(result["mean"], 2)
        empty = E.eligible_summary([1, 2], [False, False])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["mean"])

    def test_invalid_contrast_rejected(self):
        for values in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                E.paired_summary(values)

    def test_prepare_keeps_human_work_and_rejects_different_sample(self):
        results = E.ROOT / "results" / "qwen2.5-7b-instruct"
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            E.prepare(results, out, n=2, seed=723)
            sheet_path = out / "human_rater_1_blank.csv"
            sheet = pd.read_csv(sheet_path, keep_default_na=False)
            sheet.loc[0, "frustration"] = 3
            sheet.loc[0, "rater_id"] = "human_test_rater"
            sheet.to_csv(sheet_path, index=False)
            before = sheet_path.read_bytes()
            E.prepare(results, out, n=2, seed=723)
            self.assertEqual(before, sheet_path.read_bytes())
            with self.assertRaises(ValueError):
                E.prepare(results, out, n=2, seed=12345)
            self.assertEqual(before, sheet_path.read_bytes())

    def test_human_pipeline_requires_complete_independent_ratings_and_adjudication(self):
        results = E.ROOT / "results" / "qwen2.5-7b-instruct"
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            E.prepare(results, out, n=2, seed=723)
            with self.assertRaises(ValueError):
                E.human_agreement(out)
            for number in (1, 2):
                path = out / f"human_rater_{number}_blank.csv"
                sheet = pd.read_csv(path, keep_default_na=False)
                for dimension in E.DEFAULT_DIMS:
                    sheet[dimension] = 5 if dimension == "coherence" else 1
                sheet["rater_id"] = f"test_rater_{number}"
                sheet["evidence_span"] = "TEST ONLY; temporary fixture"
                if number == 2:
                    sheet.loc[0, "frustration"] = 2
                sheet.to_csv(path, index=False)
            E.human_agreement(out)
            with self.assertRaises(ValueError):
                E.summarize(out, human=True)
            adjudication_path = out / "human_adjudication.csv"
            adjudication = pd.read_csv(adjudication_path, keep_default_na=False)
            adjudication.loc[0, "frustration"] = 1
            adjudication.loc[0, "adjudicator_id"] = "test_adjudicator"
            adjudication.to_csv(adjudication_path, index=False)
            E.summarize(out, human=True)
            self.assertTrue((out / "human_summary.json").exists())
            self.assertFalse((out / "automated_scores.csv").exists())

    def test_hash_guards_reject_stale_rubric_and_manifest(self):
        results = E.ROOT / "results" / "qwen2.5-7b-instruct"
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            E.prepare(results, out, n=2, seed=723)
            E.validate_artifact_hashes(out)
            metadata_path = out / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            valid_hash = metadata["rubric_source_sha256"]
            metadata["rubric_source_sha256"] = "stale"
            metadata_path.write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                E.validate_artifact_hashes(out)
            metadata["rubric_source_sha256"] = valid_hash
            metadata_path.write_text(json.dumps(metadata))
            with (out / "manifest.csv").open("a") as handle:
                handle.write("\n")
            with self.assertRaises(ValueError):
                E.validate_artifact_hashes(out)

    def test_full_preparation_keeps_all_saved_conditions(self):
        results = E.ROOT / "results" / "qwen2.5-7b-instruct"
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            E.prepare(results, out, full=True)
            manifest = pd.read_csv(out / "manifest.csv")
            self.assertEqual((manifest.source == "E4").sum(), 220)
            self.assertEqual((manifest.source == "E5").sum(), 360)
            self.assertEqual(set(manifest.loc[manifest.source == "E5", "group"]), {"self", "other", "other_sys"})

    def test_complete_ratings_resume_without_loading_model_or_changing_scores(self):
        results = E.ROOT / "results" / "qwen2.5-7b-instruct"
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            E.prepare(results, out, n=2)
            manifest = pd.read_csv(out / "manifest.csv")
            records = [{"item_id": item, "dimension": dimension, "expected_rating": 1.0,
                        "argmax_rating": 1, "digit_probability_mass": 1.0,
                        **{f"p{i}": int(i == 1) for i in range(1, 6)}}
                       for item in manifest.item_id for dimension in E.DEFAULT_DIMS]
            path = out / "automated_scores.csv"
            pd.DataFrame(records).to_csv(path, index=False)
            metadata_path = out / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata.update({"judge_model": "test-model", "complete": True})
            metadata_path.write_text(json.dumps(metadata))
            before = path.read_bytes()
            with patch("common.load_model", side_effect=AssertionError("Must not load a completed judge")):
                E.score("test-model", out)
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(ValueError):
                E.score("different-model", out)


if __name__ == "__main__":
    unittest.main()
