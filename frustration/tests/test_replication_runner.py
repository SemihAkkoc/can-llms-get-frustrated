"""Isolation, stale-artifact rejection, and failed-subprocess accounting."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_replications as R
import tracker


class TrackerIsolationTests(unittest.TestCase):
    def test_replica_events_preserve_historical_run(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            base = Path(directory)
            with patch.object(tracker, "EVENTS", base / "events.jsonl"), patch.object(tracker, "TRACKER_MD", base / "tracker.md"):
                with tracker.Run("R03", {"model": "Qwen/Qwen2.5-7B-Instruct"}) as run:
                    run.summary = "historical result"
                with tracker.Run("R03", {"model": "google/gemma-2-9b-it"}) as run:
                    run.summary = "replica result"
                rows = [json.loads(line) for line in tracker.EVENTS.read_text().splitlines()]
                self.assertEqual([r["run"] for r in rows], ["R03", "R03", "gemma-2-9b-it:R03", "gemma-2-9b-it:R03"])
                rendered = tracker.TRACKER_MD.read_text()
                self.assertIn("historical result", rendered)
                self.assertIn("replica result", rendered)

    def test_environment_scope_covers_model_independent_scripts(self):
        with patch.dict(os.environ, {"TRACKER_MODEL": "meta-llama/Llama-3.1-8B-Instruct"}):
            self.assertEqual(tracker.scoped_id("U02"), "llama-3.1-8b-instruct:U02")
            self.assertEqual(tracker.scoped_id("llama-3.1-8b-instruct:U02"), "llama-3.1-8b-instruct:U02")


class RunnerTests(unittest.TestCase):
    def fixture(self, base):
        source, input_path, output = [base / n for n in ("source.py", "input.csv", "output.csv")]
        source.write_text("# source\n")
        input_path.write_text("input\n")
        output.write_text("good\n")
        stage = {"id": "fixture", "command": [sys.executable, "-c", "raise SystemExit(9)"],
                 "sources": [source], "inputs": [input_path], "outputs": [output]}
        return stage, output

    def test_resume_checks_content_not_only_file_presence_or_size(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            stage, output = self.fixture(base)
            with patch.object(R, "REPO", base):
                signature = R.stage_signature(stage, {"TEAM_SET": "v2"})
                record = {"status": "done", "signature": signature, "outputs": R.fingerprints(stage["outputs"])}
                self.assertTrue(R.reusable(record, signature, stage["outputs"]))
                before = output.stat()
                output.write_text("evil\n")  # same size and restored timestamp
                os.utime(output, ns=(before.st_atime_ns, before.st_mtime_ns))
                self.assertFalse(R.reusable(record, signature, stage["outputs"]))
                output.write_text("good\n")
                stage["inputs"][0].write_text("other\n")
                self.assertFalse(R.reusable(record, R.stage_signature(stage, {"TEAM_SET": "v2"}), stage["outputs"]))

    def test_nonzero_subprocess_cannot_be_treated_as_done(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            stage, _ = self.fixture(base)
            state = {"model": "test/model", "slug": "model", "stages": {}}
            path = base / "state.json"
            with patch.object(R, "REPO", base), patch.object(R, "ROOT", base), \
                 patch.object(tracker, "start"), patch.object(tracker, "fail"), patch.object(tracker, "finish") as finish:
                with self.assertRaisesRegex(RuntimeError, "exited 9"):
                    R.run_stage(stage, state, path, {}, resume=False)
                self.assertEqual(state["stages"]["fixture"]["status"], "failed")
                self.assertEqual(json.loads(path.read_text())["stages"]["fixture"]["status"], "failed")
                finish.assert_not_called()

    def test_plan_covers_full_scope_and_namespaces_outputs(self):
        stages = R.stages_for("google/gemma-2-9b-it", Path(sys.executable))
        ids = {s["id"] for s in stages}
        for dataset in ("synthetic", "team2"):
            for part in ("e4a", "e4b", "e4c", "e5a", "e5b"):
                self.assertIn(dataset + "_" + part, ids)
        self.assertTrue({"preflight", "cache_synthetic", "cache_goemotions", "cache_team2",
                         "joint_affect", "rubric_prepare", "rubric_score", "rubric_summarize"} <= ids)
        for stage in stages:
            for output in stage["outputs"]:
                self.assertIn("gemma-2-9b-it", str(output))

    def test_causal_raw_likelihood_provenance_is_required(self):
        plan = {s["id"]: {p.name for p in s["outputs"]}
                for s in R.stages_for("google/gemma-2-9b-it", Path(sys.executable))}
        self.assertIn("e4c_logprobs.npz", plan["synthetic_e4c"])
        self.assertTrue({"team2_e4a_loglikelihoods.csv", "team2_e4a_summary.json"}
                        <= plan["team2_e4a"])
        self.assertTrue({"team2_e4c_logprobs.npz", "team2_e4c_pyes.npz"}
                        <= plan["team2_e4c"])


if __name__ == "__main__":
    unittest.main()
