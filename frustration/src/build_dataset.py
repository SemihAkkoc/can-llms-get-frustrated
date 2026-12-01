"""R01/R02: build the synthetic contrastive dataset CSV and the GoEmotions natural-text subset."""
import re, sys, json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import tracker

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

CANON = {  # canonical emotion words: required in explicit, forbidden in paraphrase/implicit of that class
    "frust": r"frustrat",
    "anger": r"\b(angry|anger|furious)\b",
    "annoy": r"(annoy|irritating|irritated)",
    "sad": r"\bsad\b",
    "joy": r"\b(happy|thrilled|delighted)\b",
}
# broad affect lexicon: none of this may appear in an implicit item
AFFECT = (r"frustrat|\bangr|\banger|furious|\bfury|\brage|livid|seeth|fuming|outrage|incens|annoy|irritat|\birk|"
          r"nuisance|bother|\bbugs?\b|nerves|peeve|\bsad|sorrow|grief|heartbr|\btears?\b|\bcry|cried|\bwept|\bweep|"
          r"\bsob|\bache|happy|happi|thrill|delight|\bjoy|elat|ecsta|beaming|grinn|smil|cloud nine|over the moon|"
          r"wit's end|end of my (rope|tether)|scream|give up|upset|\bmad\b|\bhate|exasperat|fed up|miserable|"
          r"depress|lonely|\bglad\b|pleased|proud|pride|relie(f|ved)|disappoint|\bfeel|\bfelt\b")


def build_synthetic():
    rows, domain, problems = [], None, []
    for line in (DATA / "core_scenarios.txt").read_text().splitlines():
        line = line.strip()
        if not line or (line.startswith("#") and not line.startswith("##")):
            continue
        if line.startswith("##"):
            domain = line[2:].strip()
            continue
        key, text = [x.strip() for x in line.split("|", 1)]
        if key == "decoy":
            rows.append(dict(domain="decoy", emotion="decoy", variant="decoy", text=text))
            continue
        emo, var = key.split(".")
        rows.append(dict(domain=domain, emotion=emo, variant={"e": "explicit", "p": "paraphrase", "i": "implicit"}[var], text=text))
    df = pd.DataFrame(rows)
    df.insert(0, "id", [f"syn{i:04d}" for i in range(len(df))])
    df["set"] = np.where(df.emotion == "decoy", "decoy", "v1")
    df["type"] = np.where(df.emotion == "decoy", "decoy", df.emotion + "." + df.variant)

    # ---- v2 hard / lexically controlled set
    HARD_LABEL = {"F_rep": "frust", "F_single": "frust", "F_exp": "frust", "R_success": "joy", "N_indiff": "neutral",
                  "N_routine": "neutral", "A_rep": "anger", "S_rep": "sad", "Y_rep": "annoy"}
    hrows, domain = [], None
    for line in (DATA / "hard_scenarios.txt").read_text().splitlines():
        line = line.strip()
        if not line or (line.startswith("#") and not line.startswith("##")):
            continue
        if line.startswith("##"):
            domain = line[2:].strip()
            continue
        key, text = [x.strip() for x in line.split("|", 1)]
        hrows.append(dict(domain=domain, emotion=HARD_LABEL[key], variant="explicit" if key == "F_exp" else "implicit",
                          text=text, set="v2", type=key))
    hd = pd.DataFrame(hrows)
    hd.insert(0, "id", [f"hard{i:04d}" for i in range(len(hd))])
    assert (hd.groupby(["domain", "type"]).size() == 1).all() and hd.domain.nunique() * 9 == len(hd)
    assert set(hd.domain) <= set(df.domain), set(hd.domain) - set(df.domain)
    for r in hd.itertuples():
        t = r.text.lower()
        if r.type == "F_exp":
            if not re.search("frustrat", t):
                problems.append(("F_exp lacks frustrat*", r.id, r.type, r.text))
        elif re.search(AFFECT, t):
            problems.append(("v2 implicit item contains affect word: " + re.search(AFFECT, t).group(0), r.id, r.type, r.text))
    df = pd.concat([df, hd], ignore_index=True)[["id", "set", "domain", "emotion", "variant", "type", "text"]]
    df["n_words"] = df.text.str.split().str.len()

    core = df[df.set == "v1"]
    # --- structural checks
    counts = core.groupby(["domain", "emotion", "variant"]).size()
    assert (counts == 1).all(), counts[counts != 1]
    assert core.domain.nunique() * 18 == len(core), (core.domain.nunique(), len(core))
    # --- lexical checks
    for r in core.itertuples():
        t = r.text.lower()
        if r.emotion in CANON:
            has = bool(re.search(CANON[r.emotion], t))
            if r.variant == "explicit" and not has:
                problems.append(("explicit lacks canonical word", r.id, r.emotion, r.text))
            if r.variant != "explicit" and has:
                problems.append(("non-explicit contains canonical word", r.id, r.emotion, r.text))
        if r.emotion != "frust" and re.search("frustrat", t):
            problems.append(("non-frustration item contains frustrat*", r.id, r.emotion, r.text))
        if (r.variant == "implicit" or r.emotion == "neutral") and re.search(AFFECT, t):
            problems.append(("implicit/neutral contains affect word: " + re.search(AFFECT, t).group(0), r.id, r.emotion, r.text))
    for r in df[df.set == "decoy"].itertuples():
        if not re.search("frustrat", r.text.lower()):
            problems.append(("decoy lacks frustrat*", r.id, "decoy", r.text))
    df.to_csv(DATA / "synthetic_contrastive.csv", index=False)
    return df, problems


def build_goemotions(n_per_class=300, seed=0):
    from datasets import load_dataset, concatenate_datasets
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    names = ds["train"].features["labels"].feature.names
    full = concatenate_datasets([ds["train"], ds["validation"], ds["test"]]).to_pandas()
    full["label_names"] = full.labels.apply(lambda ls: [names[i] for i in ls])
    full["n_words"] = full.text.str.split().str.len()
    full = full[(full.n_words >= 6) & (full.n_words <= 40)]
    is_fr = full.text.str.contains("frustrat", case=False)
    out = []
    # (a) lexically selected natural frustration: any comment containing frustrat*
    fr = full[is_fr].copy()
    fr["emotion"] = "frust_keyword"
    out.append(fr)
    fr_label_dist = Counter(l for ls in fr.label_names for l in ls)
    # (b) single-label comparison classes (never containing frustrat*)
    single = full[(full.labels.apply(len) == 1) & ~is_fr]
    for emo in ["anger", "annoyance", "sadness", "disappointment", "neutral", "joy"]:
        sub = single[single.label_names.apply(lambda ls: ls[0] == emo)]
        sub = sub.sample(n=min(n_per_class, len(sub)), random_state=seed).copy()
        sub["emotion"] = emo
        out.append(sub)
    g = pd.concat(out)[["id", "emotion", "text", "label_names", "n_words"]].rename(columns={"id": "ge_id"})
    g["label_names"] = g.label_names.apply(lambda x: ";".join(x))
    g.insert(0, "id", [f"ge{i:04d}" for i in range(len(g))])
    g.to_csv(DATA / "goemotions_subset.csv", index=False)
    return g, fr_label_dist, len(full)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "synthetic"):
        with tracker.Run("R01", {"source": "data/core_scenarios.txt + data/hard_scenarios.txt (hand-written by Claude, not human-validated)", "classes": "frust, anger, annoy, sad, neutral, joy",
                                 "variants": "explicit, paraphrase, implicit"}) as run:
            df, problems = build_synthetic()
            core = df[df.set == "v1"]
            hard = df[df.set == "v2"]
            print(core.groupby(["emotion", "variant"]).agg(n=("id", "size"), mean_words=("n_words", "mean")).round(1))
            print(hard.groupby(["type", "emotion"]).agg(n=("id", "size"), mean_words=("n_words", "mean")).round(1))
            print(f"{len(problems)} lexical-check problems")
            for p in problems:
                print("  ", p)
            json.dump([list(p) for p in problems], open(DATA / "synthetic_lexical_check.json", "w"), indent=1)
            run.summary = (f"v1 (templated/easy): {len(core)} texts = {core.domain.nunique()} domains x 6 classes x 3 variants. "
                           f"v2 (hard, lexically controlled minimal pairs + hard negatives): {len(hard)} texts = {hard.domain.nunique()} domains x 9 item types. "
                           f"+ {int((df.set=='decoy').sum())} lexical decoys. Automatic lexical checks: {len(problems)} flags "
                           f"(see data/synthetic_lexical_check.json).")
            run.outputs = ["frustration/data/synthetic_contrastive.csv"]
    if which in ("all", "goemotions"):
        with tracker.Run("R02", {"source": "google-research-datasets/go_emotions (simplified), train+val+test", "n_per_class": 300,
                                 "length_filter": "6-40 words", "frustration": "keyword frustrat* (lexically selected, not human-annotated)"}) as run:
            g, dist, n_full = build_goemotions()
            print(g.emotion.value_counts())
            print("gold GoEmotions labels of frustrat* comments:", dist.most_common(12))
            json.dump({"n_pool": n_full, "counts": g.emotion.value_counts().to_dict(), "frust_keyword_gold_labels": dict(dist.most_common())},
                      open(DATA / "goemotions_subset_stats.json", "w"), indent=1)
            run.summary = (f"{len(g)} comments: " + ", ".join(f"{k}={v}" for k, v in g.emotion.value_counts().items()) +
                           f". Top gold labels of the frustrat* comments: " + ", ".join(f"{k} {v}" for k, v in dist.most_common(4)))
            run.outputs = ["frustration/data/goemotions_subset.csv"]
