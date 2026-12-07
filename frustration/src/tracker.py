"""Run tracker. Every script logs start/finish events to runs/events.jsonl and
re-renders ../experiment_tracker.md so progress can be checked at any time."""
import json, datetime, traceback, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # frustration/
EVENTS = ROOT / "runs" / "events.jsonl"
TRACKER_MD = ROOT.parent / "experiment_tracker.md"

# (run_id, experiment, what it does)
PLAN = [
    ("R00", "setup", "Python env (torch/transformers, MPS) + download Qwen2.5-7B-Instruct"),
    ("R01", "data", "Build synthetic contrastive dataset: v1 (40 domains x 6 classes x 3 variants), v2 hard lexically-controlled set (30 domains x 9 types), lexical decoys"),
    ("R02", "data", "GoEmotions natural-text subset (anger/annoyance/sadness/neutral/joy + keyword frustration)"),
    ("R03", "pipeline", "Cache residual-stream activations, all layers: synthetic dataset"),
    ("R04", "pipeline", "Cache residual-stream activations, all layers: GoEmotions subset"),
    ("R05", "baselines", "Baselines: TF-IDF lexical classifier, shuffled-label probes, embedding-layer probe"),
    ("R06", "E1", "Per-layer linear probes: frustration-vs-rest, pairwise, 5-way (grouped CV by domain)"),
    ("R07", "E2", "Directions: frustration vs anger/annoyance/sadness vs general negative valence"),
    ("R08", "E3", "Lexical invariance: train explicit -> test paraphrase/implicit; decoys; similarity analysis"),
    ("R09", "E4a", "Steering, logit readout: self-report emotion word probabilities vs steering vector/strength/layer"),
    ("R10", "E4b", "Steering, free generation on neutral prompts + judge ratings vs unsteered/random baselines"),
    ("R11", "E4c", "Ablation: project out frustration direction, zero-shot emotion recognition accuracy"),
    ("R12", "E5a", "Self vs user vs third-party frustration: representations at assistant turn"),
    ("R13", "E5b", "Internal (steered) vs user-induced vs instructed frustration: behaviour + projections"),
    ("R14", "E1-E5", "Replicate on Llama-3.1-8B-Instruct (gated: needs HF token)"),
    ("R15", "E1-E5", "Replicate on Gemma-2-9b-it (gated: needs HF token)"),
    # ---- second pass: the team's dataset (Data/ folder shared by a teammate)
    ("T01", "team data", "Import + audit team dataset (Data/: 100 core scenarios, 16 affect controls, 12 locus pairs)"),
    ("T02", "team pipeline", "Cache activations: team core, controls, locus transcripts (chat format)"),
    ("T03", "team E1", "Baselines + per-layer probes on team core: team train->eval split and domain-held-out CV"),
    ("T04", "team E3", "Lexical invariance on team core (explicit->implicit/paraphrased) + cross-dataset transfer team<->Claude set"),
    ("T05", "team E2", "Frustration direction vs team affect controls (anger, sadness, negative valence, refusal) + Claude-set emotions"),
    ("T06", "team E4a", "Steering with team-derived vectors: self-report emotion word probabilities"),
    ("T07", "team E4b", "Steering with team vectors: free generation on neutral prompts + judge (pre-specified L14, alpha 1.0)"),
    ("T08", "team E4c", "Ablation of team vectors: zero-shot 'is the writer frustrated?' on team eval + Claude-set emotions"),
    ("T09", "team E5a", "Team locus pairs: self-impasse vs other-impasse representations"),
    ("T10", "team E5b", "Team locus pairs: behaviour (own frustration vs empathy), unsteered and steered"),
    # ---- third pass: the extended team dataset (Data-updated/: 64 affect controls, 30 locus quadruplets; core file unchanged)
    ("U01", "team v2 data", "Import + audit Data-updated/ (core identical to Data/; 64 controls; 30 self/other x impasse/nominal locus quadruplets)"),
    ("U02", "team v2 pipeline", "Cache activations: core, 64 controls, 180 locus prompts"),
    ("U03", "team v2 E1", "Baselines + per-layer probes (core unchanged: reproducibility check of T03)"),
    ("U04", "team v2 E3", "Wording transfer, cross-dataset transfer, + GoEmotions out-of-distribution test"),
    ("U05", "team v2 E2", "Frustration direction vs 64 affect controls (16 per type) + Claude-set emotions"),
    ("U06", "team v2 E4a", "Steering, self-report emotion word: team vectors + new control vectors"),
    ("U07", "team v2 E4b", "Steering, free generation + judge (L14, alpha 1.0)"),
    ("U08", "team v2 E4c", "Ablation, 'is the writer frustrated?' (team eval + Claude set)"),
    ("U09", "team v2 E5a", "Locus quadruplets: impasse vs nominal per side, self-vs-other difference-in-differences, v_self vs v_other"),
    ("U10", "team v2 E5b", "Locus quadruplets: behaviour, unsteered and steered, format-matched nominal baselines"),
    # ---- TA feedback follow-up; pilot annotations and ratings are automated, not human gold
    ("F01", "TA data", "Review GoEmotions pilot with separate frustration annotations, retained original labels and independent human review templates"),
    ("F02", "TA E2", "Test joint anger/sadness/annoyance probe prediction of frustration with held-out evaluation"),
    ("F03", "TA E4-E5", "Define anchored frustration-specific rubric and re-score a saved-generation pilot separately from legacy ratings"),
]
ICON = {"pending": "⬜ pending", "running": "🟡 running", "done": "✅ done",
        "failed": "❌ failed", "blocked": "⛔ blocked"}


def scoped_id(run_id, model=None):
    """Keep historical Qwen IDs; isolate replicas by model slug.

    TRACKER_MODEL is useful for scripts whose Run configuration has no model.
    The Run context also infers non-Qwen model scope from its configuration.
    Already-scoped IDs are never prefixed twice.
    """
    if ":" in run_id:
        return run_id
    explicit = os.environ.get("TRACKER_MODEL")
    model = explicit or model
    if not model or (not explicit and model.split("/")[-1].lower() == "qwen2.5-7b-instruct"):
        return run_id
    return model.split("/")[-1].lower() + ":" + run_id


def _now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(ev):
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    ev["time"] = _now()
    with open(EVENTS, "a") as f:
        f.write(json.dumps(ev) + "\n")
    render()


def start(run_id, config=None):
    config = config or {}
    _log({"type": "start", "run": scoped_id(run_id, config.get("model")), "config": config})


def finish(run_id, summary="", outputs=None):
    _log({"type": "finish", "run": scoped_id(run_id), "summary": summary, "outputs": outputs or []})


def fail(run_id, err=""):
    _log({"type": "fail", "run": scoped_id(run_id), "summary": err})


def block(run_id, why=""):
    _log({"type": "block", "run": scoped_id(run_id), "summary": why})


def note(text):
    scope = os.environ.get("TRACKER_MODEL")
    _log({"type": "note", "text": f"[{scope}] {text}" if scope else text})


class Run:
    """with Run('R06', config) as r: ...; r.summary = '...'; r.outputs = [...]"""
    def __init__(self, run_id, config=None):
        self.run_id = scoped_id(run_id, (config or {}).get("model"))
        self.config, self.summary, self.outputs = config, "", []

    def __enter__(self):
        start(self.run_id, self.config)
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            finish(self.run_id, self.summary, self.outputs)
        else:
            fail(self.run_id, "".join(traceback.format_exception_only(et, ev)).strip()[:300])
        return False


def render():
    events = [json.loads(l) for l in EVENTS.read_text().splitlines() if l.strip()] if EVENTS.exists() else []
    state = {rid: {"status": "pending", "start": "", "end": "", "summary": "", "config": {}, "outputs": [], "attempts": 0}
             for rid, _, _ in PLAN}
    notes = []
    for ev in events:
        if ev["type"] == "note":
            notes.append(ev)
            continue
        s = state.setdefault(ev["run"], {"status": "pending", "start": "", "end": "", "summary": "",
                                         "config": {}, "outputs": [], "attempts": 0})
        if ev["type"] == "start":
            s.update(status="running", start=ev["time"], end="", config=ev.get("config", {}), summary="")
            s["attempts"] += 1
        elif ev["type"] == "finish":
            s.update(status="done", end=ev["time"], summary=ev.get("summary", ""), outputs=ev.get("outputs", []))
        elif ev["type"] == "fail":
            s.update(status="failed", end=ev["time"], summary=ev.get("summary", ""))
        elif ev["type"] == "block":
            s.update(status="blocked", end=ev["time"], summary=ev.get("summary", ""))

    # Replica IDs are deliberately separate rows; their events cannot replace
    # the historical R/T/U/F states. Also show custom runner-stage IDs.
    known = {rid: (exp, what) for rid, exp, what in PLAN}
    extra = []
    for rid in state:
        if rid not in known:
            base = rid.rsplit(":", 1)[-1]
            exp, what = known.get(base, ("pipeline", "Sequential replication stage"))
            extra.append((rid, exp, what))
    display_plan = PLAN + sorted(extra)
    n_done = sum(1 for rid, _, _ in PLAN if state[rid]["status"] == "done")
    L = ["# Experiment tracker — Can LLMs Get Frustrated? (CMSC723)", "",
         f"_Auto-generated by `frustration/src/tracker.py`; last update **{_now()}**. "
         f"{n_done}/{len(PLAN)} planned runs done._", "",
         "Results write-up: [results.md](results.md) · code: [frustration/src/](frustration/src/) · "
         "raw outputs: [frustration/results/](frustration/results/) · logs: [frustration/logs/](frustration/logs/)", "",
         "## Runs", "",
         "| Run | Exp. | What | Status | Started | Finished | Tries | Outcome |",
         "|---|---|---|---|---|---|---|---|"]
    for rid, exp, what in display_plan:
        s = state[rid]
        summ = s["summary"].replace("|", "\\|").replace("\n", " ")
        L.append(f"| {rid} | {exp} | {what} | {ICON[s['status']]} | {s['start']} | {s['end']} | {s['attempts'] or ''} | {summ} |")
    L += ["", "## Run configurations", ""]
    for rid, exp, what in display_plan:
        s = state[rid]
        if s["config"] or s["outputs"]:
            L.append(f"**{rid} ({exp})**")
            if s["config"]:
                L.append(f"- config: `{json.dumps(s['config'])}`")
            for o in s["outputs"]:
                L.append(f"- output: [{o}]({o})")
            L.append("")
    L += ["## Decision log", ""]
    for n in notes:
        L.append(f"- **{n['time']}** — {n['text']}")
    L.append("")
    TRACKER_MD.write_text("\n".join(L))


if __name__ == "__main__":
    render()
