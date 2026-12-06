"""Reproducible GoEmotions pilot and independent annotation forms (no model calls).

The existing keyword-selected subset is a sampling source, never frustration gold.
Run from the repository root: .venv/bin/python frustration/src/goemotions_annotation.py build
"""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
STRATA = ("anger", "annoyance", "sadness", "disappointment", "neutral", "joy")
SEED = 723
LABELS = {"yes", "no", "uncertain"}
FIELDS = ("frustration_label", "blocked_goal", "evidence_type", "experiencer", "rationale")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sample_rows(rows):
    """All keywords plus ten per other source stratum; IDs make order stable."""
    selected = [r for r in rows if r["emotion"] == "frust_keyword"]
    for stratum in STRATA:
        pool = sorted((r for r in rows if r["emotion"] == stratum), key=lambda r: r["id"])
        selected.extend(random.Random(SEED).sample(pool, 10))
    return sorted(selected, key=lambda r: r["id"])


def write_csv(path, rows, fieldnames, overwrite=True):
    path = Path(path)
    if path.exists() and not overwrite:
        if {r["id"] for r in read_csv(path)} != {r["id"] for r in rows}:
            raise ValueError("Existing annotation form has different IDs: " + str(path))
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_review(rows, expected_ids, complete=True):
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError("Review IDs must match the pilot exactly, without duplicates")
    for row in rows:
        if not complete and not row.get("frustration_label"):
            continue
        if row.get("frustration_label") not in LABELS or row.get("blocked_goal") not in LABELS:
            raise ValueError("Invalid/missing label for " + row["id"])
        if row.get("evidence_type") not in {"explicit", "implicit", "none"}:
            raise ValueError("Invalid evidence type for " + row["id"])
        if row.get("experiencer") not in {"self", "other", "general", "unclear", "none"}:
            raise ValueError("Invalid experiencer for " + row["id"])
        if not row.get("rationale", "").strip():
            raise ValueError("Missing rationale for " + row["id"])
        if row["frustration_label"] == "yes" and row["blocked_goal"] != "yes":
            raise ValueError("Positive requires identifiable blocked goal: " + row["id"])


def build(data=DATA):
    source = data / "goemotions_subset.csv"
    # Use only the standard library, with a specified RNG, for reproducibility.
    selected = sample_rows(read_csv(source))
    splits = read_csv(data / "goemotions_source_splits.csv")
    split_by_id = {row["id"]: row for row in splits}
    if len(split_by_id) != len(splits):
        raise ValueError("Duplicate IDs in original split metadata")
    for row in selected:
        meta = split_by_id[row["id"]]
        if meta["ge_id"] != row["ge_id"] or meta["source_split"] not in {"train", "validation", "test"}:
            raise ValueError("Invalid original split metadata for " + row["id"])
        row["source_split"] = meta["source_split"]
    original_fields = list(selected[0])
    write_csv(data / "goemotions_pilot_sample.csv", selected, original_fields)
    annotations = json.loads((data / "goemotions_pilot_ai_annotations.json").read_text())
    annotation_rows = annotations["annotations"]
    if set(annotation_rows) != {r["id"] for r in selected}:
        raise ValueError("AI annotation IDs differ from the deterministic sample")
    reviewed = [dict(r, **annotation_rows[r["id"]], provenance=annotations["provenance"]) for r in selected]
    validate_review(reviewed, [r["id"] for r in selected])
    write_csv(data / "goemotions_pilot_ai_review.csv", reviewed, original_fields + list(FIELDS) + ["provenance"])
    for reviewer in ("a", "b"):
        shuffled = list(selected)
        random.Random(SEED + (reviewer == "b")).shuffle(shuffled)
        blank = [dict(id=r["id"], ge_id=r["ge_id"], text=r["text"], **{f: "" for f in FIELDS}) for r in shuffled]
        # Never overwrite a person's annotations on rerun. Hide original labels and AI decisions.
        write_csv(data / ("goemotions_human_reviewer_" + reviewer + ".csv"), blank,
                  ["id", "ge_id", "text"] + list(FIELDS), overwrite=False)
    summary = {
        "status": "AI-assisted pilot only; independent human reviews pending",
        "provenance": annotations["provenance"],
        "seed": SEED,
        "sampling": "all 61 frustrat* rows plus 10 per six source strata; not representative",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "n": len(reviewed),
        "source_split_counts": dict(Counter(r["source_split"] for r in reviewed)),
        "frustration_labels": dict(Counter(r["frustration_label"] for r in reviewed)),
        "by_source_stratum": {
            s: dict(Counter(r["frustration_label"] for r in reviewed if r["emotion"] == s))
            for s in ("frust_keyword",) + STRATA
        },
        "positive_evidence": dict(Counter(r["evidence_type"] for r in reviewed if r["frustration_label"] == "yes")),
        "positive_original_label_overlap": dict(Counter(
            label for r in reviewed if r["frustration_label"] == "yes" for label in r["label_names"].split(";"))),
        "human_agreement": None,
        "limitations": ["AI review is not human gold or independent ground truth",
                        "Original corpus labels do not include frustration; keep all original labels",
                        "Nonkeyword comparison rows were prefiltered to single labels in the existing subset",
                        "Legacy transfer results pooled original train/validation/test; separate metadata now restores source splits",
                        "Enriched pilot cannot estimate corpus prevalence or settle an emotion taxonomy"],
    }
    (data / "goemotions_pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def restore_splits(arrow_dir, data=DATA):
    """Recover split membership from local official Arrow files without network use."""
    from datasets import Dataset
    source = read_csv(data / "goemotions_subset.csv")
    wanted = {row["ge_id"]: row for row in source}
    mapping, checksums = {}, {}
    for split in ("train", "validation", "test"):
        path = Path(arrow_dir) / ("go_emotions-" + split + ".arrow")
        checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in Dataset.from_file(str(path)):
            if row["id"] not in wanted:
                continue
            if row["text"] != wanted[row["id"]]["text"] or row["id"] in mapping:
                raise ValueError("Mismatched text or duplicate source ID: " + row["id"])
            mapping[row["id"]] = split
    if set(mapping) != set(wanted):
        raise ValueError("Cached Arrow files do not cover all local source IDs")
    write_csv(data / "goemotions_source_splits.csv",
              [dict(id=r["id"], ge_id=r["ge_id"], source_split=mapping[r["ge_id"]]) for r in source],
              ["id", "ge_id", "source_split"])
    metadata = {
        "source": "Cached official google-research-datasets/go_emotions simplified Arrow files; matched ge_id and exact text offline",
        "cache_fingerprint": Path(arrow_dir).name,
        "arrow_sha256": checksums,
        "n_verified": len(source), "network_downloads": False,
    }
    (data / "goemotions_source_splits_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def agreement(review_a, review_b, sample=DATA / "goemotions_pilot_sample.csv"):
    """Three-way exact agreement/kappa; disagreements require human adjudication."""
    sample_rows = read_csv(sample)
    ids = [r["id"] for r in sample_rows]
    a, b = read_csv(review_a), read_csv(review_b)
    validate_review(a, ids)
    validate_review(b, ids)
    expected = {r["id"]: r for r in sample_rows}
    for row in a + b:
        for field in ("ge_id", "text"):
            if field in expected[row["id"]] and row.get(field) != expected[row["id"]][field]:
                raise ValueError("Changed source " + field + " for " + row["id"])
    a, b = {r["id"]: r for r in a}, {r["id"]: r for r in b}
    observed = sum(a[i]["frustration_label"] == b[i]["frustration_label"] for i in ids) / len(ids)
    pa = Counter(a[i]["frustration_label"] for i in ids)
    pb = Counter(b[i]["frustration_label"] for i in ids)
    chance = sum(pa[label] * pb[label] for label in LABELS) / len(ids) ** 2
    return {"n": len(ids), "exact_agreement": observed,
            "cohens_kappa_three_way": (observed - chance) / (1 - chance) if chance < 1 else None,
            "disagreement_ids": [i for i in ids if any(a[i][f] != b[i][f] for f in FIELDS[:4])],
            "adjudication": "Resolve all listed label/evidence/experiencer disagreements before creating human gold"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("build")
    restore = subs.add_parser("restore-splits")
    restore.add_argument("--arrow-dir", type=Path, required=True,
                         help="Local directory containing go_emotions-{train,validation,test}.arrow")
    ap = subs.add_parser("agreement")
    ap.add_argument("review_a", type=Path)
    ap.add_argument("review_b", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "build":
            output = build()
        elif args.command == "restore-splits":
            output = restore_splits(args.arrow_dir)
        else:
            output = agreement(args.review_a, args.review_b)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(output, indent=2))
