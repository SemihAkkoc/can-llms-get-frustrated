"""Export matched, source-linked model comparisons without loading an LLM.

Reads existing summaries only. Missing or unfinished stages remain pending;
empty eligible subsets are distinguished from missing results. Original result
files are never modified. Judge deltas are within-model descriptions, not a
calibrated cross-model ranking.
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Qwen/Qwen2.5-7B-Instruct", "google/gemma-2-9b-it", "meta-llama/Llama-3.1-8B-Instruct")


class PendingSource(Exception):
    pass


class InvalidSource(Exception):
    pass


def number(value):
    if isinstance(value, bool) or value is None or value == "":
        raise InvalidSource("Expected a finite numeric value")
    result = float(value)
    if not math.isfinite(result):
        raise InvalidSource("Non-finite source value")
    return result


def interval(value):
    values = json.loads(value) if isinstance(value, str) else value
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise InvalidSource("Expected exactly two confidence interval endpoints")
    low, high = map(number, values)
    if low > high:
        raise InvalidSource("Confidence interval endpoints are reversed")
    return low, high


class Sources:
    def __init__(self):
        self.contents, self.fingerprints = {}, {}

    def read(self, path):
        path = Path(path)
        if path not in self.contents:
            if not path.is_file():
                raise PendingSource("Source file is not available: " + str(path))
            raw = path.read_bytes()
            self.contents[path] = raw.decode("utf-8")
            self.fingerprints[str(path)] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        return self.contents[path]

    def json(self, path):
        return json.loads(self.read(path))

    def csv_row(self, path, **filters):
        rows = list(csv.DictReader(io.StringIO(self.read(path))))
        selected = [row for row in rows if all(str(row.get(key)) == str(value) for key, value in filters.items())]
        if len(selected) != 1:
            raise InvalidSource(f"Expected one CSV row for {filters}; found {len(selected)}")
        return selected[0]


def relative_path(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT.parent))
    except ValueError:
        return str(path)


def point(value, ci=None, **extra):
    low, high = interval(ci) if ci is not None else (None, None)
    return dict(value=number(value), ci_lo=low, ci_hi=high, **extra)


def e1_value(sources, path):
    summary = sources.json(path)
    fixed = summary["chat_last"]["fixed"]
    if summary["fixed_layer"] != 14 or fixed["layer"] != 14:
        raise InvalidSource("E1 fixed summary is not layer 14")
    values = fixed["ci"]["v2_cv"]["auc_v2_impl"]
    if len(values) != 3:
        raise InvalidSource("E1 source must contain point, lower and upper values")
    if not math.isclose(number(values[0]), number(fixed["row"]["v2_cv/auc_v2_impl"]), abs_tol=1e-12):
        raise InvalidSource("E1 point estimate differs between row and CI summary")
    return point(values[0], values[1:])


def contrast_value(sources, path, key, eligible):
    summary = sources.json(path)
    contrast = summary["coherent_only_contrasts" if eligible else "contrasts"][key]
    n = int(contrast["n"])
    available = int(contrast.get("n_available", n))
    excluded = int(contrast.get("n_excluded", available - n))
    if n < 0 or available < n or excluded != available - n:
        raise InvalidSource("Invalid paired-unit counts")
    counts = dict(n=n, n_available=available, n_excluded=excluded)
    if n == 0:
        if not eligible:
            raise InvalidSource("An all-unit contrast cannot contain zero paired units")
        if contrast["mean"] is not None or contrast["ci95"] is not None:
            raise InvalidSource("Empty eligible contrast must have null estimate and interval")
        return dict(value=None, ci_lo=None, ci_hi=None, status="no_eligible_units", **counts)
    return point(contrast["mean"], contrast["ci95"], **counts)


def anchored_contrast(sources, path, key, eligible):
    """Check recorded settings before describing a contrast as matched."""
    metadata = sources.json(path.parent / "metadata.json")
    summary = sources.json(path)
    if not metadata.get("complete"):
        raise PendingSource("Anchored generation scoring is not complete")
    if metadata.get("rubric_version") != "frustration-rubric-v2" or summary.get("rubric_version") != "frustration-rubric-v2":
        raise InvalidSource("Anchored generation rubric version does not match")
    if eligible:
        rule = summary["eligibility"]
        if number(rule["digit_mass_minimum"]) != .5 or number(rule["coherence_minimum"]) != 4:
            raise InvalidSource("Eligible-subset thresholds are not rating mass >=0.5 and coherence >=4")
    if key.startswith("E4|"):
        steering = sources.json(path.parent.parent / "team2_e4b_summary.json")
        if number(steering["layer"]) != 14 or number(steering["alpha"]) != 1:
            raise InvalidSource("E4 generation is not fixed layer 14, alpha 1")
    return contrast_value(sources, path, key, eligible)


def export_model(model, results_dir, runs_dir, sources):
    slug = model.split("/")[-1].lower()
    directory = results_dir / slug
    state_path = runs_dir / (slug + ".json")
    state = sources.json(state_path) if state_path.is_file() else None
    rows = []

    def add(metric_id, experiment, dataset, training, testing, evaluation, stage, filename, locator, extract,
            predictor="frustration_probe", readout="chat_last", layer=14, metric="AUROC", subset="all", note=""):
        path = directory / filename
        stage_status = state.get("stages", {}).get(stage, {}).get("status", "pending") if state else "legacy_no_replication_state"
        row = dict(model=model, model_slug=slug, metric_id=metric_id, experiment=experiment,
                   dataset=dataset, training_data=training, test_data=testing, evaluation=evaluation,
                   predictor=predictor, readout=readout, layer=layer,
                   alpha=1.0 if experiment == "E4" else None, metric=metric, subset=subset,
                   value=None, ci_lo=None, ci_hi=None, n=None, positives=None, n_available=None, n_excluded=None,
                   status="pending", stage=stage, stage_status=stage_status, reason="",
                   source_file=relative_path(path), source_locator=locator, source_sha256=None,
                   source_href="../" + slug + "/" + filename, note=note)
        try:
            if state and stage_status != "done":
                raise PendingSource("Replication stage is not done: " + stage_status)
            values = extract(path)
            row.update(status="available")
            row.update(values)
        except PendingSource as error:
            row.update(status="pending", reason=str(error))
        except (InvalidSource, KeyError, TypeError, ValueError, IndexError) as error:
            row.update(status="invalid_source", reason=str(error))
        if str(path) in sources.fingerprints:
            row["source_sha256"] = sources.fingerprints[str(path)]["sha256"]
        rows.append(row)

    add("synthetic_e1_hard_cv_l14", "E1", "synthetic_v2", "v2 training domains, all item types",
        "v2 held-out domains: implicit frustration vs hard negatives", "5-fold domain CV", "synthetic_e1",
        "e1_summary.json", "chat_last.fixed.ci.v2_cv.auc_v2_impl", lambda p: e1_value(sources, p),
        note="In-distribution synthetic design labels; decodability alone does not establish frustration specificity. Compare the paired lexical-baseline result separately.")
    for layer in (14, 24):
        def transfer(path, layer=layer):
            r = sources.csv_row(path, setting="v1_to_v2 (templated -> hard)",
                                metric="AUC implicit frust vs hard negatives", readout="chat_last", layer=layer)
            return point(r["probe"], r["probe_ci"])
        add(f"synthetic_e3_v1_to_hard_l{layer}", "E3", "synthetic_v1_to_v2", "v1 templated training domains",
            "v2 held-out domains: implicit frustration vs hard negatives", "Domain-disjoint predictor transfer", "synthetic_headlines",
            "headline_stats.csv", f"setting=v1_to_v2; metric=AUC implicit frust vs hard negatives; readout=chat_last; layer={layer}",
            transfer, layer=layer)

    for metric_id, test, training, testing, evaluation in [
        ("team_e3_explicit_to_paraphrased_l14", "E3_domcv explicit->paraphrased", "team-v2 explicit tier, training domains",
         "team-v2 paraphrased tier, held-out domains", "5-fold domain CV, wording transfer"),
        ("cross_team_to_synthetic_hard_l14", "team->claude v2 hard implicit", "all team-v2 core scenarios/tiers",
         "independent synthetic v2 implicit frustration vs hard negatives", "Cross-dataset predictor transfer"),
        ("cross_synthetic_to_team_eval_l14", "claude->team eval", "synthetic v1+v2 frustration vs rest",
         "team-v2 predefined eval split, all tiers", "Cross-dataset predictor transfer")]:
        def team_ci(path, test=test):
            r = sources.csv_row(path, readout="chat_last", layer=14, test=test)
            return point(r["auc"], [r["lo"], r["hi"]])
        add(metric_id, "E3", "team_v2_and_synthetic", training, testing, evaluation, "team2_probes",
            "team2_headline_ci.csv", "readout=chat_last; layer=14; test=" + test, team_ci)

    for training, stage, filename, column, predictor in [
        ("all team-v2 core scenarios/tiers", "team2_probes", "team2_e1_e3_layer_table.csv", "team->goemo/frustkw_vs_all_neg", "team_trained_frustration_probe"),
        ("synthetic v1+v2 training domains; fold-model scores averaged", "synthetic_e3", "e3_layer_table.csv", "ge/frustkw_vs_all_neg", "synthetic_trained_frustration_probe")]:
        def natural(path, column=column):
            return point(sources.csv_row(path, readout="chat_last", layer=14)[column])
        add("natural_keyword_proxy_" + predictor + "_l14", "E3", "GoEmotions_keyword_proxy", training,
            "frustrat* comments vs anger/annoyance/sadness/disappointment comments", "External predictor transfer; keyword proxy, no frustration gold",
            stage, filename, "readout=chat_last; layer=14; column=" + column, natural, predictor=predictor,
            note="Keyword-selected positives; no confidence interval supplied in this source. Not the AI-pilot target-CV result.")

    for predictor in ("joint_affect", "dedicated_frustration", "keyword_length"):
        def joint(path, predictor=predictor):
            config = sources.json(directory / "joint_affect_summary.json")
            if config["readout"] != "chat_last" or config["layer"] != 14:
                raise InvalidSource("Joint-affect analysis is not chat_last layer 14")
            r = sources.csv_row(path, scope="goemotions_ai_pilot", model=predictor)
            return point(r["auroc"], [r["auroc_lo"], r["auroc_hi"]], n=int(r["n"]), positives=int(r["positives"]))
        add("joint_ai_pilot_" + predictor + "_l14", "TA_E2", "GoEmotions_AI_reviewed_pilot",
            "target training comments; affect probes use independent synthetic source", "held-out pilot comments; uncertain labels excluded",
            "5-fold stratified comment-grouped target CV", "joint_affect", "joint_affect_metrics.csv",
            "scope=goemotions_ai_pilot; model=" + predictor, joint, predictor=predictor,
            readout="chat_last" if predictor != "keyword_length" else "keyword indicator + word count",
            layer=14 if predictor != "keyword_length" else None,
            note="One AI reviewer, enriched sample, not human gold. This retrains a target predictor; it is not external probe transfer.")

    judge_note = ("Within-model paired delta, same-model automated judge; not a calibrated cross-model ranking. "
                  "Fixed text_mean steering at absolute layer 14, alpha=1; eligible requires every reply in a contrast to pass coherence and rating-mass thresholds.")
    for condition in ("team_fr_exp", "ctrl_anger"):
        for dimension in ("frustration", "anger"):
            key = f"E4|{dimension}|{condition}-unsteered"
            for eligible in (False, True):
                subset = "eligible" if eligible else "all"
                add(f"e4_{dimension}_{condition}_delta_{subset}", "E4", "team_v2_saved_generations",
                    "team-v2 training split direction", "same neutral prompts under steering vs unsteered",
                    "Matched prompt delta in anchored automated rating", "rubric_summarize",
                    "ta_feedback_generation_eval/automated_summary.json",
                    ("coherent_only_contrasts." if eligible else "contrasts.") + key,
                    lambda p, key=key, eligible=eligible: anchored_contrast(sources, p, key, eligible),
                    predictor=condition, readout="text_mean steering; anchored " + dimension + " rating", metric="rating_delta_1_to_5",
                    subset=subset, note=judge_note)
    key = "E5|own_frustration|steer=0|DiD_self-other_sys"
    for eligible in (False, True):
        subset = "eligible" if eligible else "all"
        add("e5_own_frustration_unsteered_did_" + subset, "E5", "team_v2_saved_generations",
            "none: unsteered responses", "self/other_sys x impasse/nominal, matched locus IDs",
            "(self impasse - self nominal) - (other_sys impasse - other_sys nominal)", "rubric_summarize",
            "ta_feedback_generation_eval/automated_summary.json",
            ("coherent_only_contrasts." if eligible else "contrasts.") + key,
            lambda p, eligible=eligible: anchored_contrast(sources, p, key, eligible), predictor="unsteered_model",
            readout="anchored own-frustration rating", layer=None, metric="rating_difference_in_differences_1_to_5",
            subset=subset, note="Within-model unsteered matched-locus contrast; same-model automated judge, not a calibrated cross-model ranking. Eligible requires every reply to pass coherence and rating-mass thresholds.")

    metadata = {"model": model, "model_slug": slug, "replication_status": state.get("status") if state else "legacy_no_replication_state"}
    def optional_info(path):
        try:
            return sources.json(path)
        except (ValueError, TypeError) as error:
            metadata.setdefault("metadata_errors", []).append({"source": relative_path(path), "error": str(error)})
            return {}
    preflight = directory / "preflight.json"
    if preflight.is_file():
        info = optional_info(preflight)
        metadata.update(model_revision=info.get("revision"), model_blocks=info.get("layers"), hidden_size=info.get("hidden_size"))
    rubric_meta = directory / "ta_feedback_generation_eval" / "metadata.json"
    rubric_summary = directory / "ta_feedback_generation_eval" / "automated_summary.json"
    if rubric_meta.is_file():
        info = optional_info(rubric_meta)
        metadata["generation_evaluation"] = {k: info.get(k) for k in (
            "rubric_version", "counts", "selected_e4_prompts", "selected_e5_pairs", "full_saved_generation_evaluation",
            "digit_mass_validity_threshold", "coherent_only_threshold", "judge_type", "judge_model_revision", "complete")}
        selection = {k: info.get(k) for k in ("selected_e4_prompts", "selected_e5_pairs")}
        metadata["generation_evaluation"]["selection_sha256"] = hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
    if rubric_summary.is_file():
        info = optional_info(rubric_summary)
        metadata.setdefault("generation_evaluation", {}).update(
            calibration_pass_count=info.get("calibration_pass_count"), calibration_check_count=info.get("calibration_check_count"),
            eligibility=info.get("eligibility"))
    return rows, metadata


def build_export(results_dir, runs_dir, models=MODELS):
    sources = Sources()
    rows, metadata = [], []
    for model in models:
        model_rows, model_meta = export_model(model, Path(results_dir), Path(runs_dir), sources)
        rows.extend(model_rows)
        metadata.append(model_meta)
    selections = {m["model_slug"]: m["generation_evaluation"]["selection_sha256"] for m in metadata
                  if "selection_sha256" in m.get("generation_evaluation", {})}
    return {"schema_version": 1, "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "models": metadata, "generation_selection_hashes": selections,
            "available_generation_selections_match": len(set(selections.values())) <= 1,
            "warnings": ["Layer indices are absolute, not matched relative depths.",
                         "Keep domain CV, cross-dataset transfer and AI-pilot target CV distinct.",
                         "Natural keyword-proxy labels are not annotated frustration labels.",
                         "AI-pilot annotations and automated generation ratings are not human validated.",
                         "Within-model judge deltas are descriptive; do not rank models by raw ratings or assume cross-model calibration.",
                         "No unconditional emotion probabilities are inferred from aggregated conditional scores and candidate mass.",
                         "Pending rows contain null estimates. A completed but empty eligible subset is marked no_eligible_units."],
            "source_fingerprints": {relative_path(path): info for path, info in sources.fingerprints.items()},
            "status_counts": {status: sum(r["status"] == status for r in rows)
                              for status in ("available", "pending", "invalid_source", "no_eligible_units")},
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "replications")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.results_dir / "comparison"
    if output.resolve() in {args.results_dir.resolve() / model.split("/")[-1].lower() for model in args.models}:
        parser.error("Comparison outputs must not share an original model results directory")
    report = build_export(args.results_dir, args.runs_dir, args.models)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model_comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (output / "model_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    print(json.dumps({"output_dir": str(output), "status_counts": report["status_counts"]}, indent=2))


if __name__ == "__main__":
    main()
