"""Data-integrity checks for the pilot and human-review workflow."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from goemotions_annotation import DATA, FIELDS, agreement, build, read_csv, sample_rows, validate_review


class AnnotationTests(unittest.TestCase):
    def test_sample_preserves_multilabel_source_and_ai_coverage(self):
        source = read_csv(DATA / "goemotions_subset.csv")
        selected = sample_rows(source)
        self.assertEqual(len(selected), 121)
        self.assertEqual(len({r["id"] for r in selected}), 121)
        keyword_ids = {r["id"] for r in source if r["emotion"] == "frust_keyword"}
        self.assertEqual(keyword_ids, {r["id"] for r in selected if r["emotion"] == "frust_keyword"})
        self.assertTrue(any(";" in r["label_names"] for r in selected))
        reviewed = read_csv(DATA / "goemotions_pilot_ai_review.csv")
        validate_review(reviewed, [r["id"] for r in selected])
        for before, after in zip(selected, reviewed):
            self.assertEqual({key: after[key] for key in before}, before)
            self.assertIn("not human gold", after["provenance"])

    def test_unknown_goal_cannot_be_positive(self):
        row = dict(id="one", frustration_label="yes", blocked_goal="uncertain",
                   evidence_type="explicit", experiencer="self", rationale="No goal given")
        with self.assertRaisesRegex(ValueError, "Positive requires"):
            validate_review([row], ["one"])

    def test_blank_or_duplicate_reviews_are_rejected(self):
        blank = dict(id="one", **{f: "" for f in FIELDS})
        with self.assertRaisesRegex(ValueError, "Invalid/missing label"):
            validate_review([blank], ["one"])
        with self.assertRaisesRegex(ValueError, "without duplicates"):
            validate_review([blank, blank], ["one"])

    def test_build_keeps_existing_human_decisions_and_hides_source_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            for name in ("goemotions_subset.csv", "goemotions_pilot_ai_annotations.json", "goemotions_source_splits.csv"):
                (data / name).write_bytes((DATA / name).read_bytes())
            build(data)
            form = data / "goemotions_human_reviewer_a.csv"
            original = read_csv(form)
            self.assertNotIn("label_names", original[0])
            self.assertNotIn("provenance", original[0])
            original[0]["rationale"] = "Independent note; do not replace"
            with form.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(original[0]))
                writer.writeheader()
                writer.writerows(original)
            saved = form.read_bytes()
            build(data)
            self.assertEqual(form.read_bytes(), saved)

    def test_agreement_aligns_ids_and_flags_non_label_disagreement(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            sample = directory / "sample.csv"
            sample.write_text("id\none\ntwo\n")
            rows = [dict(id="one", frustration_label="yes", blocked_goal="yes", evidence_type="explicit",
                         experiencer="self", rationale="blocked"),
                    dict(id="two", frustration_label="no", blocked_goal="no", evidence_type="none",
                         experiencer="none", rationale="denied")]
            for name, values in (("a.csv", rows), ("b.csv", list(reversed(rows)))):
                with (directory / name).open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(values)
            result = agreement(directory / "a.csv", directory / "b.csv", sample)
            self.assertEqual(result["exact_agreement"], 1)
            self.assertEqual(result["cohens_kappa_three_way"], 1)
            self.assertEqual(result["disagreement_ids"], [])


if __name__ == "__main__":
    unittest.main()
