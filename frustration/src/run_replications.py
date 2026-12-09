"""Sequential, resumable E1-E5 replication using the existing frozen datasets.

This controller does not import torch or read credentials. Each stage runs in a
fresh subprocess, with a model-scoped tracker ID and its own log. A completed
stage is reused only when its command, source files, inputs and outputs match.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import tracker

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
SRC = ROOT / "src"
DEFAULT_MODELS = ["google/gemma-2-9b-it", "meta-llama/Llama-3.1-8B-Instruct"]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprints(paths):
    """Content hashes, including large caches; no timestamp-only resume checks."""
    return {str(Path(path).relative_to(REPO)): sha256(path) for path in paths}


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def stages_for(model, python, batch=2):
    slug = model.split("/")[-1].lower()
    acts, res = ROOT / "acts" / slug, ROOT / "results" / slug
    data, figures = ROOT / "data", ROOT / "results" / "figures"
    stages = []

    def stage(name, script, args, inputs, outputs, deps=(), gpu=False):
        stages.append({"id": name, "command": [str(python), str(SRC / script), *args],
                       "sources": [SRC / script, *[SRC / dep for dep in deps]],
                       "inputs": list(inputs), "outputs": list(outputs), "gpu": gpu})

    base = ["--model", model]
    syn, ge = data / "synthetic_contrastive.csv", data / "goemotions_subset.csv"
    sa, ga = acts / "synthetic_contrastive.npz", acts / "goemotions_subset.npz"
    tc, cc, lc = [data / ("team2_" + name) for name in ("core.csv", "controls.csv", "locus.jsonl")]
    ta = [acts / ("team2_" + name + ".npz") for name in ("core", "controls", "locus")]
    probe_deps = ("common.py", "probing.py", "cpu_runtime.py")
    causal_deps = ("common.py", "probing.py", "choice_scoring.py")
    stage("preflight", "preflight_model.py", base, [tc, lc], [res / "preflight.json"], ("common.py",), True)
    stage("cache_synthetic", "cache_activations.py", base + ["--dataset", "synthetic_contrastive", "--run", "R03", "--batch", str(batch)],
          [syn], [sa], ("common.py",), True)
    stage("cache_goemotions", "cache_activations.py", base + ["--dataset", "goemotions_subset", "--run", "R04", "--batch", str(batch)],
          [ge], [ga], ("common.py",), True)
    stage("synthetic_e1", "e1_probes.py", base, [syn, sa],
          [*[res / n for n in ("baselines.json", "baseline_oof.npz", "e1_layer_table.csv", "e1_oof.npz", "e1_summary.json")],
           figures / ("e1_layer_curves_" + slug + ".png")], probe_deps)
    stage("synthetic_e2", "e2_directions.py", base, [syn, sa],
          [*[res / n for n in ("directions.npz", "e2_layer_table.csv", "e2_summary.json")],
           figures / ("e2_directions_" + slug + ".png")], probe_deps)
    stage("synthetic_e3", "e3_lexical.py", base, [syn, ge, sa, ga, res / "baselines.json"],
          [res / "e3_layer_table.csv", res / "e3_summary.json", figures / ("e3_lexical_" + slug + ".png")], probe_deps)
    stage("synthetic_headlines", "headline_stats.py", base, [syn, sa], [res / "headline_stats.csv"], (*probe_deps, "headline_metrics.py"))
    for part, name, outputs in [
        ("a", "synthetic_e4a", ["e4a_logit_readout.csv", "e4a_agg.csv", "e4a_summary.json"]),
        ("b", "synthetic_e4b", ["e4b_generations.csv", "e4b_summary.json", "judge_on_dataset.csv"]),
        ("c", "synthetic_e4c", ["e4c_ablation.csv", "e4c_summary.json", "e4c_logprobs.npz"])]:
        stage(name, "e4_steering.py", [part, *base], [syn, sa, res / "directions.npz", res / "e2_layer_table.csv"],
              [res / n for n in outputs], causal_deps, True)
    stage("synthetic_e5a", "e5_self_vs_user.py", ["a", *base], [syn, sa, res / "directions.npz", res / "e2_layer_table.csv"],
          [res / n for n in ("e5a_stimuli.csv", "e5a_layer_table.csv", "e5a_summary.json")], causal_deps, True)
    stage("synthetic_e5b", "e5_self_vs_user.py", ["b", *base], [syn, sa, res / "directions.npz", res / "e2_layer_table.csv"],
          [res / n for n in ("e5b_generations.csv", "e5b_summary.json")], causal_deps, True)
    stage("cache_team2", "team_cache.py", base + ["--batch", str(batch)], [tc, cc, lc], ta,
          ("common.py", "teamcfg.py"), True)
    stage("team2_probes", "team_probe.py", base, [syn, ge, sa, ga, tc, cc, *ta, res / "directions.npz"],
          [res / ("team2_" + n) for n in ("baselines.json", "e1_e3_layer_table.csv", "e2_layer_table.csv", "directions.npz", "headline_ci.csv", "e2_refusal_chat.json")],
          (*probe_deps, "teamcfg.py"))
    for part, name, outputs in [
        ("d", "team2_e5a", ["e5a_locus_table.csv"]),
        ("a", "team2_e4a", ["e4a_agg.csv", "e4a_loglikelihoods.csv", "e4a_summary.json"]),
        ("b", "team2_e4b", ["e4b_generations.csv", "e4b_summary.json", "judge_on_core.csv"]),
        ("c", "team2_e4c", ["e4c_ablation.csv", "e4c_summary.json", "e4c_logprobs.npz", "e4c_pyes.npz"]),
        ("e", "team2_e5b", ["e5b_generations.csv", "e5b_summary.json"])]:
        stage(name, "team_causal.py", [part, *base],
              [syn, sa, tc, cc, lc, *ta, res / "directions.npz", res / "e2_layer_table.csv", res / "team2_directions.npz"],
              [res / ("team2_" + n) for n in outputs], (*causal_deps, "teamcfg.py"), True)
    pilot = data / "goemotions_pilot_ai_review.csv"
    stage("joint_affect", "joint_affect.py", base + ["--pilot", str(pilot)], [syn, ge, sa, ga, pilot],
          [res / ("joint_affect_" + n) for n in ("metrics.csv", "contrasts.csv", "oof.csv", "summary.json")])
    review = res / "ta_feedback_generation_eval"
    generation_inputs = [res / "team2_e4b_generations.csv", res / "team2_e5b_generations.csv", lc]
    stage("rubric_prepare", "evaluate_generations.py", ["prepare", *base], generation_inputs,
          [review / "manifest.csv"], ("evaluation_rubric.py",))
    stage("rubric_score", "evaluate_generations.py", ["score", *base, "--batch-size", str(batch)],
          [review / "manifest.csv"], [review / "automated_scores.csv"],
          ("evaluation_rubric.py", "common.py", "choice_scoring.py"), True)
    stage("rubric_summarize", "evaluate_generations.py", ["summarize", *base],
          [review / "manifest.csv", review / "automated_scores.csv"],
          [review / "automated_summary.json", review / "automated_condition_means.csv"], ("evaluation_rubric.py",))
    stage("synthetic_figures", "make_figures.py", base,
          [res / n for n in ("e4a_agg.csv", "e4b_summary.json", "e4c_ablation.csv", "e5a_layer_table.csv", "e5a_summary.json", "e5b_summary.json")],
          [figures / (name + "_" + slug + ".png") for name in ("e4a_steering_logits", "e4b_generation_judge", "e4c_ablation", "e5a_experiencer", "e5b_behaviour")], ("common.py",))
    stage("team2_figures", "make_team_figures.py", base,
          [res / ("team2_" + n) for n in ("e1_e3_layer_table.csv", "e2_layer_table.csv", "baselines.json", "e4a_agg.csv", "e4b_summary.json", "e4c_ablation.csv", "e5a_locus_table.csv", "e5b_summary.json")],
          [figures / ("team2_" + name + "_" + slug + ".png") for name in ("e1_e3", "e2", "e4a", "e4b", "e4c", "e5")], ("common.py", "teamcfg.py"))
    return stages


def stage_signature(stage, environment):
    missing = [str(p) for p in stage["sources"] + stage["inputs"] if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required stage inputs are missing: " + ", ".join(missing))
    return {"command": stage["command"], "environment": environment,
            "sources": fingerprints(stage["sources"]), "inputs": fingerprints(stage["inputs"])}


def reusable(previous, signature, outputs):
    if previous.get("status") != "done" or previous.get("signature") != signature:
        return False
    if any(not p.is_file() for p in outputs):
        return False
    return previous.get("outputs") == fingerprints(outputs)


def run_stage(stage, state, state_path, environment, resume=True):
    record = state["stages"].setdefault(stage["id"], {"status": "pending", "attempts": 0})
    try:
        signature = stage_signature(stage, environment)
    except Exception as error:
        record.update(status="failed", ended=now(), error=str(error))
        atomic_json(state_path, state)
        tracker.fail(state["slug"] + ":stage/" + stage["id"], str(error))
        raise
    if resume and reusable(record, signature, stage["outputs"]):
        print(f"[{state['model']}] verified completed stage: {stage['id']}", flush=True)
        return
    record.pop("error", None)
    record.update(status="running", started=now(), ended=None, signature=signature,
                  attempts=record.get("attempts", 0) + 1)
    log_dir = ROOT / "logs" / "replications" / state["slug"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{stage['id']}.attempt-{record['attempts']:02d}.log"
    record["log"] = str(log.relative_to(REPO))
    atomic_json(state_path, state)
    run_id = state["slug"] + ":stage/" + stage["id"]
    tracker.start(run_id, {"model": state["model"], "command": stage["command"], "log": record["log"]})
    print(f"[{state['model']}] starting {stage['id']}; log: {record['log']}", flush=True)
    process = None
    started = time.monotonic()
    try:
        with log.open("w") as handle:
            process = subprocess.Popen(stage["command"], cwd=str(REPO), env={**os.environ, **environment},
                                       stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            returncode = process.wait()
        if returncode:
            raise RuntimeError(f"Stage {stage['id']} exited {returncode}; inspect {record['log']}")
        missing = [str(p) for p in stage["outputs"] if not p.is_file()]
        if missing:
            raise RuntimeError("Stage exited successfully but required outputs are absent: " + ", ".join(missing))
        record.update(status="done", ended=now(), elapsed_seconds=time.monotonic() - started,
                      outputs=fingerprints(stage["outputs"]))
        tracker.finish(run_id, f"Completed in {record['elapsed_seconds']:.1f}s", list(record["outputs"]))
    except BaseException as error:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      ended=now(), error=str(error))
        tracker.fail(run_id, str(error))
        raise
    finally:
        atomic_json(state_path, state)


def run_model(model, args):
    slug = model.split("/")[-1].lower()
    state_path = ROOT / "runs" / "replications" / (slug + ".json")
    plan = stages_for(model, args.python, args.batch)
    selection = set(args.stages or [s["id"] for s in plan])
    unknown = selection - {s["id"] for s in plan}
    if unknown:
        raise ValueError("Unknown stage(s): " + ", ".join(sorted(unknown)))
    env = {"TRACKER_MODEL": model, "TEAM_SET": "v2", "FRUSTRATION_N_JOBS": str(args.jobs),
           "FRUSTRATION_BLAS_THREADS": "1", "FRUSTRATION_BATCH_SIZE": str(args.batch),
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1", "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": "0",
           "PYTHONPYCACHEPREFIX": "/private/tmp/cmsc723-pycache", "MPLCONFIGDIR": "/private/tmp/cmsc723-matplotlib"}
    if args.offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.revision:
        env["FRUSTRATION_MODEL_REVISION"] = args.revision
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "model": model, "slug": slug, "created": now(), "stages": {s["id"]: {"status": "pending", "attempts": 0} for s in plan}}
    if state["model"] != model:
        raise ValueError("Model identifier differs from existing state")
    state.pop("error", None)
    state.update(updated=now(), status="running", requested_stages=sorted(selection),
                 scope="Full fixed-dataset E1-E5 on synthetic and team v2, plus TA follow-up",
                 stage_order=[s["id"] for s in plan])
    atomic_json(state_path, state)
    milestone = slug + ":" + ("R15" if "gemma" in slug else "R14" if "llama" in slug else "PIPELINE")
    tracker.start(milestone, {"model": model, "stages": [s["id"] for s in plan], "revision": args.revision,
                              "offline": args.offline, "state": str(state_path.relative_to(REPO))})
    try:
        for stage in plan:
            if stage["id"] in selection:
                run_stage(stage, state, state_path, env, resume=args.resume)
        # A subset request never certifies unselected stages from old state.
        complete = len(selection) == len(plan) and all(
            state["stages"].get(s["id"], {}).get("status") == "done" for s in plan)
        state["status"] = "complete" if complete else "partial"
        if complete:
            tracker.finish(milestone, "All synthetic/team-v2 E1-E5 and TA follow-up stages completed and artifact hashes verified.",
                           [str(state_path.relative_to(REPO))])
        return complete
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        tracker.fail(milestone, str(error))
        raise
    finally:
        state["updated"] = now()
        atomic_json(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--revision", help="Pinned Hugging Face revision; requires exactly one --models entry")
    parser.add_argument("--offline", action="store_true", help="Use only already cached model/tokenizer files")
    parser.add_argument("--stages", nargs="+", help="Explicit stage subset; others remain pending, never silently completed")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--list", action="store_true", help="Print the sequential plan without running or modifying anything")
    args = parser.parse_args()
    if args.batch < 1 or args.jobs < 1:
        parser.error("--batch and --jobs must be positive")
    if args.revision and len(args.models) != 1:
        parser.error("--revision requires exactly one model")
    if args.list:
        for model in args.models:
            for stage in stages_for(model, args.python, args.batch):
                print(json.dumps({"model": model, "stage": stage["id"], "gpu": stage["gpu"], "command": stage["command"]}))
        return
    lock_id = hashlib.sha256(str(REPO).encode()).hexdigest()[:16]
    with open("/private/tmp/cmsc723-replications-" + lock_id + ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another replication runner is active for this workspace")
        for model in args.models:
            run_model(model, args)


if __name__ == "__main__":
    main()
