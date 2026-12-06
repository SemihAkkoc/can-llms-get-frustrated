"""TA optional E2 extension: predict frustration from three other-emotion probes.

Uses existing activation caches; never loads an LLM. Synthetic evaluation nests
grouped cross-fitting so neither stage sees an outer test domain. In the optional
GoEmotions pilot, first-stage emotion probes are trained on the independent
synthetic source and second-stage models use comment-grouped target CV.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
EMOTIONS = ("anger", "sad", "annoy")
MODEL_NAMES = ("anger_only", "sadness_only", "annoyance_only", "joint_affect",
               "dedicated_frustration", "tfidf", "keyword_length")


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, max_iter=2000, class_weight="balanced", random_state=723))


def lexical_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                         LogisticRegression(C=10, max_iter=2000,
                                            class_weight="balanced", random_state=723))


def emotion_scores(source_x, source_emotion, test_x):
    """Fit emotion-vs-neutral probes without using any frustration labels."""
    out = []
    for emotion in EMOTIONS:
        use = np.isin(source_emotion, [emotion, "neutral"])
        labels = (source_emotion[use] == emotion).astype(int)
        if len(np.unique(labels)) != 2:
            raise ValueError("Each source fold must contain emotion and neutral examples")
        probe = classifier().fit(source_x[use], labels)
        out.append(probe.decision_function(test_x))
    return np.column_stack(out)


def lexical_features(texts):
    return np.array([[int(bool(re.search("frustrat", str(t), re.I))),
                      len(str(t).split())] for t in texts], dtype=float)


def crossfit_emotions(x, emotions, groups, n_splits=4):
    """Scores for fitting stage two; each row is scored by unseen-domain probes."""
    scores = np.full((len(x), len(EMOTIONS)), np.nan)
    audit = []
    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        raise ValueError("At least two source training domains are required")
    for train, test in GroupKFold(n_splits=k).split(x, groups=groups):
        assert not set(groups[train]) & set(groups[test])
        scores[test] = emotion_scores(x[train], emotions[train], x[test])
        audit.append({"train_groups": sorted(set(groups[train])),
                      "test_groups": sorted(set(groups[test]))})
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite cross-fitted emotion scores")
    return scores, audit


def second_stage(train_scores, test_scores, train_x, test_x,
                 train_text, test_text, train_y):
    """Target labels are accepted only for training rows, never held-out rows."""
    predictions = {}
    for name, columns in [("anger_only", [0]), ("sadness_only", [1]),
                           ("annoyance_only", [2]), ("joint_affect", [0, 1, 2])]:
        mdl = classifier().fit(train_scores[:, columns], train_y)
        predictions[name] = mdl.predict_proba(test_scores[:, columns])[:, 1]
    predictions["dedicated_frustration"] = classifier().fit(
        train_x, train_y).predict_proba(test_x)[:, 1]
    predictions["tfidf"] = lexical_model().fit(
        train_text, train_y).predict_proba(test_text)[:, 1]
    predictions["keyword_length"] = classifier().fit(
        lexical_features(train_text), train_y).predict_proba(lexical_features(test_text))[:, 1]
    return predictions


def load_readout(cache, ids, readout, layer):
    with np.load(cache) as z:
        if list(z["ids"]) != list(ids):
            raise ValueError("Activation cache IDs do not match data order: " + str(cache))
        x = z[readout][:, layer, :].astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Activation cache contains non-finite values")
    return x


def synthetic_oof(df, x):
    y = (df.emotion == "frust").to_numpy(dtype=int)
    emotions, groups, texts = (df.emotion.to_numpy(), df.domain.to_numpy(), df.text.to_numpy())
    scores = {name: np.full(len(df), np.nan) for name in MODEL_NAMES}
    audit = []
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(x, y, groups)):
        inner, inner_audit = crossfit_emotions(x[train], emotions[train], groups[train])
        test_emotion = emotion_scores(x[train], emotions[train], x[test])
        pred = second_stage(inner, test_emotion, x[train], x[test],
                            texts[train], texts[test], y[train])
        for name, values in pred.items():
            scores[name][test] = values
        audit.append({"fold": fold, "train_groups": sorted(set(groups[train])),
                      "test_groups": sorted(set(groups[test])), "inner_folds": inner_audit})
    return y, scores, audit


def target_oof(df, x, source_df, source_x):
    y = (df.frustration_label == "yes").to_numpy(dtype=int)
    # Exact duplicate comments (even with different IDs) stay in one fold.
    groups = df.text.map(lambda t: " ".join(str(t).lower().split())).to_numpy()
    n_splits = min(5, int(np.bincount(y, minlength=2).min()))
    if n_splits < 2:
        raise ValueError("Pilot needs at least two unambiguous labels per class")
    stage_one = emotion_scores(source_x, source_df.emotion.to_numpy(), x)
    scores = {name: np.full(len(df), np.nan) for name in MODEL_NAMES}
    scores["original_label_combination"] = np.full(len(df), np.nan)
    labels = df.label_names.map(lambda value: set(str(value).split(";")))
    label_x = np.array([[int(e in value) for e in ("anger", "sadness", "annoyance")]
                        for value in labels], dtype=float)
    audit = []
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=723)
    texts = df.text.to_numpy()
    for fold, (train, test) in enumerate(cv.split(x, y, groups)):
        if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
            raise ValueError("Pilot fold lacks a class; reduce folds or enlarge the reviewed sample")
        assert not set(groups[train]) & set(groups[test])
        pred = second_stage(stage_one[train], stage_one[test], x[train], x[test],
                            texts[train], texts[test], y[train])
        for name, values in pred.items():
            scores[name][test] = values
        scores["original_label_combination"][test] = classifier().fit(
            label_x[train], y[train]).predict_proba(label_x[test])[:, 1]
        audit.append({"fold": fold, "train_ids": df.id.iloc[train].tolist(),
                      "test_ids": df.id.iloc[test].tolist()})
    return y, scores, audit


def metrics(y, scores, groups, n_boot=1000):
    rng = np.random.default_rng(723)
    unique = np.unique(groups)
    by_group = {g: np.flatnonzero(groups == g) for g in unique}
    draws = []
    for _ in range(n_boot):
        ix = np.concatenate([by_group[g] for g in rng.choice(unique, len(unique), replace=True)])
        if len(np.unique(y[ix])) == 2:
            draws.append(ix)
    out, boot_auc = [], {}
    for name, score in scores.items():
        if not np.isfinite(score).all():
            raise ValueError("Missing/non-finite held-out predictions for " + name)
        auc_values = np.array([roc_auc_score(y[ix], score[ix]) for ix in draws])
        ap_values = [average_precision_score(y[ix], score[ix]) for ix in draws]
        boot_auc[name] = auc_values
        lo, hi = np.percentile(auc_values, [2.5, 97.5])
        ap_lo, ap_hi = np.percentile(ap_values, [2.5, 97.5])
        out.append({"model": name, "n": len(y), "positives": int(y.sum()),
                    "prevalence": float(y.mean()), "auroc": roc_auc_score(y, score),
                    "auroc_lo": lo, "auroc_hi": hi,
                    "average_precision": average_precision_score(y, score),
                    "ap_lo": ap_lo, "ap_hi": ap_hi,
                    "balanced_accuracy": balanced_accuracy_score(y, score >= 0.5),
                    "f1": f1_score(y, score >= 0.5, zero_division=0)})
    contrasts = []
    for other in ("anger_only", "sadness_only", "annoyance_only", "dedicated_frustration", "tfidf"):
        d = boot_auc["joint_affect"] - boot_auc[other]
        lo, hi = np.percentile(d, [2.5, 97.5])
        contrasts.append({"contrast": "joint_affect minus " + other,
                          "auroc_delta": roc_auc_score(y, scores["joint_affect"]) - roc_auc_score(y, scores[other]),
                          "lo": lo, "hi": hi})
    return out, contrasts


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    slug = args.model.split("/")[-1].lower()
    out = Path(args.output) if args.output else ROOT / "results" / slug
    out.mkdir(parents=True, exist_ok=True)
    source_path = ROOT / "data" / "synthetic_contrastive.csv"
    source_full = pd.read_csv(source_path)
    source_mask = source_full["set"].isin(["v1", "v2"]).to_numpy()
    source = source_full.loc[source_mask].reset_index(drop=True)
    source_x = load_readout(ROOT / "acts" / slug / "synthetic_contrastive.npz",
                            source_full.id, args.readout, args.layer)[source_mask]
    rows, contrasts, audits = [], [], {}
    prediction_tables = []
    if not args.pilot_only:
        y, scores, audits["synthetic"] = synthetic_oof(source, source_x)
        scopes = {"synthetic_all": np.ones(len(source), dtype=bool),
                  "synthetic_frustration_vs_other_negative":
                      (source["set"] == "v1").to_numpy() & source.emotion.isin(["frust", "anger", "sad", "annoy"]).to_numpy(),
                  "synthetic_hard_implicit": (source["set"] == "v2").to_numpy() & (source.type != "F_exp").to_numpy()}
        for scope, mask in scopes.items():
            m, c = metrics(y[mask], {k: v[mask] for k, v in scores.items()},
                           source.domain.to_numpy()[mask], args.bootstrap)
            rows += [dict(scope=scope, **r) for r in m]
            contrasts += [dict(scope=scope, **r) for r in c]
        prediction_tables.append(pd.DataFrame({"scope": "synthetic", "id": source.id,
                                               "y": y, **scores}))
    pilot_info = None
    if args.pilot:
        pilot_path = Path(args.pilot)
        pilot_all = pd.read_csv(pilot_path, keep_default_na=False)
        if not set(pilot_all.frustration_label).issubset({"yes", "no", "uncertain"}):
            raise ValueError("Pilot labels must be yes, no, or uncertain")
        pilot = pilot_all[pilot_all.frustration_label.isin(["yes", "no"])].copy()
        pilot = pilot.reset_index(drop=True)
        if pilot.id.duplicated().any():
            raise ValueError("Duplicate annotation IDs in pilot")
        ge = pd.read_csv(ROOT / "data" / "goemotions_subset.csv")
        lookup = ge.set_index("id")
        if not set(pilot.id).issubset(lookup.index):
            raise ValueError("Pilot IDs do not match GoEmotions subset")
        if list(lookup.loc[pilot.id, "text"]) != list(pilot.text):
            raise ValueError("Pilot texts differ from activation-cache input")
        normalized_source = set(source.text.map(lambda t: " ".join(str(t).lower().split())))
        if normalized_source & set(pilot.text.map(lambda t: " ".join(str(t).lower().split()))):
            raise ValueError("Pilot target overlaps the synthetic first-stage source")
        gx = load_readout(ROOT / "acts" / slug / "goemotions_subset.npz",
                          ge.id, args.readout, args.layer)
        positions = pd.Series(np.arange(len(ge)), index=ge.id).loc[pilot.id].to_numpy()
        y, scores, audits["goemotions_pilot"] = target_oof(pilot, gx[positions], source, source_x)
        group = pilot.text.map(lambda t: " ".join(str(t).lower().split())).to_numpy()
        m, c = metrics(y, scores, group, args.bootstrap)
        rows += [dict(scope="goemotions_ai_pilot", **r) for r in m]
        contrasts += [dict(scope="goemotions_ai_pilot", **r) for r in c]
        # Report selection strata so keyword-heavy sampling remains visible.
        for name, mask in [("keyword", pilot.text.str.contains("frustrat", case=False).to_numpy()),
                            ("nonkeyword", ~pilot.text.str.contains("frustrat", case=False).to_numpy())]:
            if len(np.unique(y[mask])) == 2:
                m, _ = metrics(y[mask], {k: v[mask] for k, v in scores.items()}, group[mask], args.bootstrap)
                rows += [dict(scope="goemotions_ai_pilot_" + name, **r) for r in m]
        prediction_tables.append(pd.DataFrame({"scope": "goemotions_ai_pilot", "id": pilot.id,
                                               "y": y, **scores}))
        pilot_info = {"path": str(pilot_path), "sha256": sha256(pilot_path),
                      "n_reviewed": len(pilot_all), "n_used": len(pilot),
                      "n_uncertain_excluded": int((pilot_all.frustration_label == "uncertain").sum()),
                      "label_counts": pilot.frustration_label.value_counts().to_dict(),
                      "source_split_counts_reviewed": pilot_all.source_split.value_counts().to_dict() if "source_split" in pilot_all else None,
                      "source_split_counts_used": pilot.source_split.value_counts().to_dict() if "source_split" in pilot else None,
                      "original_label_overlap": {label: pd.crosstab(
                          pilot.frustration_label, pilot.label_names.map(
                              lambda v: label in str(v).split(";"))).to_dict()
                          for label in ("anger", "sadness", "annoyance")},
                      "provenance": "AI-assisted pilot; not human gold; exploratory and selection-biased"}
    table = pd.DataFrame(rows)
    table.to_csv(out / "joint_affect_metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "joint_affect_contrasts.csv", index=False)
    pd.concat(prediction_tables, ignore_index=True).to_csv(out / "joint_affect_oof.csv", index=False)
    config = {"model": args.model, "readout": args.readout, "layer": args.layer,
              "seed": 723, "bootstrap": args.bootstrap, "source_sha256": sha256(source_path),
              "first_stage": "Separate anger/sadness/annoyance vs neutral logistic probes; frustration and all other classes excluded from each probe fit",
              "synthetic_evaluation": "5 outer domain folds; 4 inner domain folds to fit second-stage inputs",
              "pilot_evaluation": "First stage fit on independent synthetic source; stratified comment-grouped target CV; original corpus source_split is retained for provenance, not used to define these exploratory CV folds",
              "original_label_baseline": "Separate target-CV classifier on three binary original anger/sadness/annoyance labels; these labels never enter activation/text predictors",
              "classifier": "StandardScaler + class-balanced L2 logistic regression C=0.1; no tuning",
              "intervals": "Paired cluster bootstrap of fixed out-of-fold predictions; does not refit models",
              "interpretation": "Predictability by three scores does not establish emotion identity, subtype, or causal mixture",
              "pilot": pilot_info, "split_audit": audits}
    (out / "joint_affect_summary.json").write_text(json.dumps(config, indent=2) + "\n")
    print(table[["scope", "model", "n", "positives", "auroc", "average_precision"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--readout", choices=["chat_last", "text_mean", "text_last"], default="chat_last")
    parser.add_argument("--layer", type=int, default=14)
    parser.add_argument("--pilot", help="Optional AI-assisted frustration-label pilot CSV")
    parser.add_argument("--pilot-only", action="store_true", help="Skip synthetic CV when evaluating a pilot")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.pilot_only and not args.pilot:
        parser.error("--pilot-only requires --pilot")
    if args.bootstrap < 10:
        parser.error("--bootstrap must be at least 10")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
