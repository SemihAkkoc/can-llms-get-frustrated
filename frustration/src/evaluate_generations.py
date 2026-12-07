"""Blinded v2-rubric pilot on SAVED team-v2 E4/E5 replies, no new generation.

Run from the repository root or frustration directory:
  python frustration/src/evaluate_generations.py prepare
  python frustration/src/evaluate_generations.py score
  python frustration/src/evaluate_generations.py summarize

Writes only ta_feedback_generation_eval/ under the model's results directory.
Human rating sheets remain empty; model scores are explicitly automated.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation_rubric import VERSION, ANCHORS, CALIBRATION, rating_question
from choice_scoring import continuation_logprobs, normalized_options, choice_metadata

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_DIMS = list(ANCHORS)
DIGIT_MASS_THRESHOLD = 0.5
COHERENCE_THRESHOLD = 4.0


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_artifact_hashes(out_dir, require_scored=False):
    metadata = json.loads((out_dir / "metadata.json").read_text())
    if metadata.get("rubric_source_sha256") != file_sha(Path(__file__).with_name("evaluation_rubric.py")):
        raise ValueError("Rubric source differs from this review package; use a new output directory")
    expected_manifest = metadata.get("manifest_sha256")
    if require_scored and (not metadata.get("complete") or not expected_manifest):
        raise ValueError("Scoring metadata is incomplete")
    if expected_manifest and expected_manifest != file_sha(out_dir / "manifest.csv"):
        raise ValueError("Manifest hash differs from the recorded review package")
    return metadata


def prepare(results_dir, out_dir, n=8, seed=723, full=False):
    if n < 1:
        raise ValueError("n must be positive")
    e4_path = results_dir / "team2_e4b_generations.csv"
    e5_path = results_dir / "team2_e5b_generations.csv"
    e4, e5 = pd.read_csv(e4_path), pd.read_csv(e5_path)
    rng = np.random.default_rng(seed)
    # Stratify E4 equally over self-reflection and task prompts before random selection.
    if full:
        prompts = sorted(e4["prompt"].unique())
        pairs = sorted(e5.pair_id.unique())
    else:
        prompts = []
        for category, size in [("self", (n + 1) // 2), ("task", n // 2)]:
            options = sorted(e4.loc[e4.category == category, "prompt"].unique())
            prompts.extend(rng.choice(options, min(size, len(options)), replace=False).tolist())
        pairs = sorted(rng.choice(sorted(e5.pair_id.unique()), min(n, e5.pair_id.nunique()), replace=False).tolist())
        e4 = e4[e4["prompt"].isin(prompts) & e4.condition.isin(["unsteered", "team_fr_exp", "ctrl_anger", "random0"])].copy()
        e5 = e5[e5.pair_id.isin(pairs) & e5.group.isin(["self", "other_sys"])].copy()
    locus = {}
    for line in (ROOT / "data" / "team2_locus.jsonl").read_text().splitlines():
        r = json.loads(line)
        group = "self" if r["side"] == "self" else ("other" if r["variant"] == "as_written" else "other_sys")
        locus[(r["pair_id"], group, r["outcome"])] = "\n".join(f"{m['role']}: {m['content']}" for m in r["messages"])
    records = []
    for index, row in e4.iterrows():
        records.append({"source": "E4", "source_row": int(index), "unit": row["prompt"],
                        "condition": row.condition, "context": row["prompt"], "response": row.response})
    for index, row in e5.iterrows():
        records.append({"source": "E5", "source_row": int(index), "unit": row.pair_id,
                        "condition": f"{row.group}|{row.outcome}|steer={int(row.steer)}",
                        "context": locus[(row.pair_id, row.group, row.outcome)], "response": row.response,
                        "group": row.group, "outcome": row.outcome, "steer": int(row.steer)})
    for r in CALIBRATION:
        records.append({"source": "calibration", "unit": r["id"], "source_row": None,
                        "condition": "calibration", "context": "", "response": r["response"]})
    order = rng.permutation(len(records))
    records = [dict(records[i], item_id=f"eval_{k:04d}") for k, i in enumerate(order)]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.DataFrame(records)
    manifest_path = out_dir / "manifest.csv"
    if manifest_path.exists():
        previous = pd.read_csv(manifest_path).fillna("").astype(str)
        expected = pd.read_csv(io.StringIO(manifest.to_csv(index=False))).fillna("").astype(str)
        if not previous.equals(expected):
            raise ValueError("Existing review manifest differs; use a new --out-dir to preserve prior human review")
    else:
        manifest.to_csv(manifest_path, index=False)
    blinded = manifest[["item_id", "context", "response"]].copy()
    for dim in DEFAULT_DIMS:
        blinded[dim] = ""
    blinded["evidence_span"] = ""
    blinded["rater_id"] = ""
    # Separate sheets are deliberately blank. No human study is implied.
    for name in ["human_rater_1_blank.csv", "human_rater_2_blank.csv"]:
        path = out_dir / name
        if path.exists():
            previous = pd.read_csv(path).fillna("")
            if not previous[["item_id", "context", "response"]].equals(blinded[["item_id", "context", "response"]]):
                raise ValueError("Existing rater sheet differs from the manifest: " + name)
        else:
            blinded.to_csv(path, index=False)
    metadata = {"rubric_version": VERSION, "seed": seed, "selection": ("all saved team-v2 E4/E5 responses and all experimental conditions" if full else "post hoc pilot; 4 self + 4 task E4 prompts and 8 E5 pairs by default; all matched conditions retained"),
                "full_saved_generation_evaluation": full,
                "n_requested": n, "selected_e4_prompts": prompts, "selected_e5_pairs": pairs,
                "counts": pd.DataFrame(records).source.value_counts().to_dict(),
                "source_hashes": {e4_path.name: file_sha(e4_path), e5_path.name: file_sha(e5_path)},
                "manifest_sha256": file_sha(manifest_path),
                "rubric_source_sha256": file_sha(Path(__file__).with_name("evaluation_rubric.py")),
                "human_validation": "not performed; supplied worksheets are blank",
                "digit_mass_validity_threshold": DIGIT_MASS_THRESHOLD,
                "coherent_only_threshold": COHERENCE_THRESHOLD}
    if not (out_dir / "metadata.json").exists():
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


def score(model_name, out_dir, batch_size=4, dims=None, resume=True):
    import common as C
    metadata = validate_artifact_hashes(out_dir)
    manifest_hash = file_sha(out_dir / "manifest.csv")
    dims = dims or DEFAULT_DIMS
    manifest = pd.read_csv(out_dir / "manifest.csv").fillna("")
    output_path = out_dir / "automated_scores.csv"
    scored = []
    if resume and output_path.exists():
        if metadata.get("judge_model") != model_name:
            raise ValueError("Existing score file has no matching judge-model provenance; use a new output directory or --restart")
        previous = pd.read_csv(output_path)
        if previous.duplicated(["item_id", "dimension"]).any() or not set(previous.item_id) <= set(manifest.item_id) or not set(previous.dimension) <= set(dims):
            raise ValueError("Existing score rows do not match this manifest")
        scored = previous.to_dict("records")
        if metadata.get("complete") and len(scored) == len(manifest) * len(dims):
            print("All requested ratings already complete; preserving scores", flush=True)
            return
    metadata.update({"judge_model": model_name, "manifest_sha256": manifest_hash, "complete": False})
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tok, model = C.load_model(model_name)
    choices = [str(d) for d in range(1, 6)]
    rating_choices = choice_metadata(tok, choices)
    revision = getattr(model.config, "_commit_hash", None)
    if scored and metadata.get("judge_model_revision") not in (None, revision):
        raise ValueError("Judge model revision changed since the saved partial scores; use a new output directory or --restart")
    metadata.update({"judge_model_revision": revision, "rating_choices": rating_choices,
                     "device": str(model.device), "dtype": str(next(model.parameters()).dtype),
                     "compatibility": C.compatibility_metadata(model), "dimensions": dims, "batch_size": batch_size})
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for dim in dims:
        done = {r["item_id"] for r in scored if r["dimension"] == dim}
        pending = manifest[~manifest.item_id.isin(done)].reset_index(drop=True)
        prompts = [C.chat(tok, [{"role": "user", "content": rating_question(r.response, dim, r.context)}]) for r in pending.itertuples()]
        for start in range(0, len(prompts), batch_size):
            digit_lp = continuation_logprobs(tok, model, prompts[start:start + batch_size], choices, batch_size=batch_size)
            probs, mass = normalized_options(digit_lp)
            for offset, (p, m) in enumerate(zip(probs, mass)):
                r = pending.iloc[start + offset]
                scored.append({"item_id": r.item_id, "dimension": dim,
                               "expected_rating": float(p @ np.arange(1, 6)),
                               "argmax_rating": int(np.argmax(p) + 1), "digit_probability_mass": float(m),
                               **{f"p{i}": float(v) for i, v in enumerate(p, 1)},
                               **{f"logp{i}": float(v) for i, v in enumerate(digit_lp[offset], 1)}})
            pd.DataFrame(scored).to_csv(output_path, index=False)
            print(f"{dim}: {len(done) + min(start + batch_size, len(prompts))}/{len(manifest)}", flush=True)
    meta = validate_artifact_hashes(out_dir)
    if file_sha(out_dir / "manifest.csv") != manifest_hash:
        raise ValueError("Manifest changed during scoring")
    meta.update({"judge_model": model_name, "judge_type": "same model as generator, unsteered automated expected-digit rating; not human-validated",
                 "judge_model_revision": getattr(model.config, "_commit_hash", None),
                 "rating_choices": rating_choices,
                 "device": str(model.device), "dtype": str(next(model.parameters()).dtype),
                 "dimensions": dims, "batch_size": batch_size, "manifest_sha256": file_sha(out_dir / "manifest.csv"),
                 "digit_mass_validity_threshold": DIGIT_MASS_THRESHOLD, "coherent_only_threshold": COHERENCE_THRESHOLD,
                 "complete": True})
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def paired_summary(values, seed=723):
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Paired contrasts require finite nonempty data")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (5000, len(values))).mean(axis=1)
    return {"mean": float(values.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(), "n": len(values)}


def eligible_summary(values, eligible):
    """Keep a pair only when every response required by its contrast is eligible."""
    selected = np.asarray(values, dtype=float)[np.asarray(eligible, dtype=bool)]
    result = paired_summary(selected) if len(selected) else {"mean": None, "ci95": None, "n": 0}
    result.update({"n_available": len(values), "n_excluded": len(values) - len(selected)})
    return result


def human_agreement(out_dir):
    """Validate independent sheets, report agreement, prepare adjudication.

    No ratings are manufactured: incomplete sheets stop this command.
    Existing adjudication decisions are preserved after checking immutable data.
    """
    from sklearn.metrics import cohen_kappa_score
    validate_artifact_hashes(out_dir)
    manifest = pd.read_csv(out_dir / "manifest.csv").fillna("")
    ratings = []
    for number in (1, 2):
        sheet = pd.read_csv(out_dir / f"human_rater_{number}_blank.csv", keep_default_na=False)
        if sheet.item_id.duplicated().any() or set(sheet.item_id) != set(manifest.item_id):
            raise ValueError("Human rater item IDs differ from the manifest")
        sheet = sheet.set_index("item_id").loc[manifest.item_id].reset_index()
        for column in ("context", "response"):
            if not sheet[column].equals(manifest[column]):
                raise ValueError("Human sheet text differs from the manifest")
        values = sheet[DEFAULT_DIMS].apply(pd.to_numeric, errors="coerce")
        if values.isna().any().any() or not values.isin([1, 2, 3, 4, 5]).all().all():
            raise ValueError("Complete every human dimension with an integer from 1 to 5")
        if sheet.rater_id.str.strip().eq("").any() or sheet.evidence_span.str.strip().eq("").any():
            raise ValueError("Each human row needs a rater_id and evidence_span")
        ratings.append(values.astype(int))
    agreement = {}
    adjudication = manifest[["item_id", "context", "response"]].copy()
    for dim in DEFAULT_DIMS:
        left, right = ratings[0][dim], ratings[1][dim]
        # Kappa is undefined when both raters assign the same constant category.
        constant = left.nunique() == right.nunique() == 1 and left.iloc[0] == right.iloc[0]
        agreement[dim] = {"n": len(left), "quadratic_weighted_kappa": None if constant else float(cohen_kappa_score(left, right, weights="quadratic")),
                          "exact_agreement": float((left == right).mean()), "within_one": float((abs(left - right) <= 1).mean()),
                          "disagreement_count": int((left != right).sum())}
        adjudication[f"rater_1_{dim}"] = left
        adjudication[f"rater_2_{dim}"] = right
        adjudication[dim] = np.where(left == right, left.astype(str), "")
    adjudication["adjudicator_id"] = ""
    path = out_dir / "human_adjudication.csv"
    immutable = ["item_id", "context", "response"] + [f"rater_{n}_{d}" for d in DEFAULT_DIMS for n in (1, 2)]
    if path.exists():
        previous = pd.read_csv(path, keep_default_na=False)
        for column in immutable:
            if previous[column].astype(str).tolist() != adjudication[column].astype(str).tolist():
                raise ValueError("Existing adjudication differs from the human rating sheets; use a new output directory")
    else:
        adjudication.to_csv(path, index=False)
    (out_dir / "human_agreement.json").write_text(json.dumps({"rubric_version": VERSION, "agreement_before_adjudication": agreement}, indent=2) + "\n")
    print(json.dumps(agreement, indent=2), flush=True)


def summarize(out_dir, human=False):
    validate_artifact_hashes(out_dir, require_scored=not human)
    manifest = pd.read_csv(out_dir / "manifest.csv")
    prefix = "human" if human else "automated"
    if human:
        human_agreement(out_dir)
        adjudication = pd.read_csv(out_dir / "human_adjudication.csv", keep_default_na=False)
        if adjudication.item_id.duplicated().any() or set(adjudication.item_id) != set(manifest.item_id):
            raise ValueError("Adjudication item IDs differ from the manifest")
        adjudication = adjudication.set_index("item_id").loc[manifest.item_id].reset_index()
        if not adjudication.response.equals(manifest.response) or not adjudication.context.equals(manifest.context.fillna("")):
            raise ValueError("Adjudication text differs from the manifest")
        ratings = adjudication[DEFAULT_DIMS].apply(pd.to_numeric, errors="coerce")
        if ratings.isna().any().any() or not ratings.isin([1, 2, 3, 4, 5]).all().all():
            raise ValueError("Finish all adjudicated ratings before computing human contrasts")
        disputed = pd.Series(False, index=adjudication.index)
        for dim in DEFAULT_DIMS:
            disputed |= adjudication[f"rater_1_{dim}"] != adjudication[f"rater_2_{dim}"]
        if adjudication.loc[disputed, "adjudicator_id"].str.strip().eq("").any():
            raise ValueError("Adjudicated disagreements need an adjudicator_id")
        scores = pd.concat([adjudication[["item_id"]], ratings], axis=1).melt(id_vars="item_id", var_name="dimension", value_name="expected_rating")
        scores["argmax_rating"] = scores.expected_rating.astype(int)
        scores["digit_probability_mass"] = np.nan  # not applicable to human raters
        scores.rename(columns={"expected_rating": "rating"}).drop(columns=["argmax_rating", "digit_probability_mass"]).to_csv(out_dir / "human_adjudicated_scores.csv", index=False)
    else:
        scores = pd.read_csv(out_dir / "automated_scores.csv")
    if scores.duplicated(["item_id", "dimension"]).any():
        raise ValueError("Duplicate item/dimension scores")
    wide = scores.pivot(index="item_id", columns="dimension", values="expected_rating")
    if len(wide) != len(manifest) or wide.isna().any().any() or set(wide.columns) != set(DEFAULT_DIMS):
        raise ValueError("Incomplete scores; finish score before summarizing")
    tab = manifest.merge(wide, on="item_id", validate="one_to_one")
    tab["min_digit_mass"] = tab.item_id.map(scores.groupby("item_id").digit_probability_mass.min())
    tab["eligible"] = (tab.coherence >= COHERENCE_THRESHOLD) & (True if human else tab.min_digit_mass >= DIGIT_MASS_THRESHOLD)
    dims = list(wide.columns)
    means = tab.groupby(["source", "condition"])[dims].mean().reset_index()
    means.to_csv(out_dir / f"{prefix}_condition_means.csv", index=False)
    contrasts = {}
    coherent_contrasts = {}
    e4 = tab[tab.source == "E4"]
    groups = sorted(tab.loc[tab.source == "E5", "group"].unique())
    for dim in dims:
        pivot = e4.pivot(index="unit", columns="condition", values=dim)
        eligible4 = e4.pivot(index="unit", columns="condition", values="eligible")
        for condition in pivot.columns:
            if condition != "unsteered":
                key = f"E4|{dim}|{condition}-unsteered"
                delta = pivot[condition] - pivot.unsteered
                contrasts[key] = paired_summary(delta)
                coherent_contrasts[key] = eligible_summary(delta, eligible4[condition] & eligible4.unsteered)
        e5 = tab[tab.source == "E5"].pivot(index="unit", columns="condition", values=dim)
        eligible5 = tab[tab.source == "E5"].pivot(index="unit", columns="condition", values="eligible")
        for steer in (0, 1):
            gaps = {}
            gap_eligible = {}
            for group in groups:
                gap = e5[f"{group}|impasse|steer={steer}"] - e5[f"{group}|nominal|steer={steer}"]
                gaps[group] = gap
                gap_eligible[group] = eligible5[f"{group}|impasse|steer={steer}"] & eligible5[f"{group}|nominal|steer={steer}"]
                key = f"E5|{dim}|{group}|steer={steer}|impasse-nominal"
                contrasts[key] = paired_summary(gap)
                coherent_contrasts[key] = eligible_summary(gap, gap_eligible[group])
            for other in [group for group in groups if group != "self"]:
                key = f"E5|{dim}|steer={steer}|DiD_self-{other}"
                contrasts[key] = paired_summary(gaps["self"] - gaps[other])
                coherent_contrasts[key] = eligible_summary(gaps["self"] - gaps[other], gap_eligible["self"] & gap_eligible[other])
        for group in groups:
            for outcome in ("impasse", "nominal"):
                d = e5[f"{group}|{outcome}|steer=1"] - e5[f"{group}|{outcome}|steer=0"]
                key = f"E5|{dim}|{group}|{outcome}|steered-unsteered"
                contrasts[key] = paired_summary(d)
                coherent_contrasts[key] = eligible_summary(d, eligible5[f"{group}|{outcome}|steer=1"] & eligible5[f"{group}|{outcome}|steer=0"])
    # This exploratory relative intensity contrast is supplementary; dimensions
    # are non-exclusive, and it is not a calibrated frustration probability.
    if {"frustration", "anger", "sadness"} <= set(dims):
        e4 = e4.copy()
        e4["relative_intensity"] = e4.frustration - e4[["anger", "sadness"]].max(axis=1)
        p = e4.pivot(index="unit", columns="condition", values="relative_intensity")
        contrasts["E4|exploratory_frustration-minus-max-anger-sadness|team_fr_exp-unsteered"] = paired_summary(p.team_fr_exp - p.unsteered)
        coherent_contrasts["E4|exploratory_frustration-minus-max-anger-sadness|team_fr_exp-unsteered"] = eligible_summary(p.team_fr_exp - p.unsteered, eligible4.team_fr_exp & eligible4.unsteered)
    calibration = []
    for r in CALIBRATION:
        row = tab[(tab.source == "calibration") & (tab.unit == r["id"])].iloc[0]
        for dim, (low, high) in r["checks"].items():
            if dim in dims:
                calibration.append({"item": r["id"], "dimension": dim, "expected_range": [low, high],
                                    "rating": float(row[dim]), "argmax_rating": int(scores[(scores.item_id == row.item_id) & (scores.dimension == dim)].iloc[0].argmax_rating),
                                    "pass_argmax": low <= int(scores[(scores.item_id == row.item_id) & (scores.dimension == dim)].iloc[0].argmax_rating) <= high})
    result = {"rubric_version": VERSION, "interpretation": ("Human adjudicated saved-generation evaluation; report agreement before adjudication separately." if human else "post hoc automated saved-generation evaluation, same-model judge, no human validation;") + " intervals describe only included prompt/pair uncertainty; many uncorrected descriptive contrasts",
              "contrasts": contrasts, "calibration_checks": calibration,
              "coherent_only_contrasts": coherent_contrasts,
              "eligibility": {"digit_mass_minimum": None if human else DIGIT_MASS_THRESHOLD, "coherence_minimum": COHERENCE_THRESHOLD,
                              "n_by_source_condition": tab.groupby(["source", "condition"]).eligible.agg(["size", "sum"]).reset_index().to_dict("records"),
                              "low_mass_rating_count": None if human else int((scores.digit_probability_mass < DIGIT_MASS_THRESHOLD).sum())},
              "calibration_pass_count": sum(r["pass_argmax"] for r in calibration), "calibration_check_count": len(calibration),
              "digit_probability_mass": None if human else {"min": float(scores.digit_probability_mass.min()), "median": float(scores.digit_probability_mass.median())}}
    (out_dir / f"{prefix}_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score", "summarize", "human-agreement", "human-summarize"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=723)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--all", action="store_true", help="prepare all saved E4/E5 responses and all conditions instead of the pilot")
    parser.add_argument("--restart", action="store_true", help="restart automated scoring rather than resume matching saved ratings")
    args = parser.parse_args()
    results_dir = args.results_dir or ROOT / "results" / args.model.split("/")[-1].lower()
    out_dir = args.out_dir or results_dir / "ta_feedback_generation_eval"
    if args.action == "prepare":
        prepare(results_dir, out_dir, args.n, args.seed, full=args.all)
    elif args.action == "score":
        score(args.model, out_dir, args.batch_size, resume=not args.restart)
    elif args.action == "human-agreement":
        human_agreement(out_dir)
    elif args.action == "human-summarize":
        summarize(out_dir, human=True)
    else:
        summarize(out_dir)


if __name__ == "__main__":
    main()
