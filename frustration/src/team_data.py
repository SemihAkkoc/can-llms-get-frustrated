"""T01: import the team dataset from ../Data (shared by a teammate) into pipeline files, and audit it.
Inputs  (read-only): <Data folder>/frustration_scenarios.json, e2_effect_control.json (v1) or e2_affect_control.json (v2), e5_locus_pairs.json
Outputs: frustration/data/<prefix>core.csv, <prefix>controls.csv, <prefix>locus.jsonl, <prefix>audit.json   (prefix and folder from teamcfg.py)"""
import json, re, collections
from pathlib import Path
import numpy as np, pandas as pd
import tracker
import teamcfg as TC
TP = TC.P

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / TC.SRC
CTRL_FILE = next(f for f in ("e2_affect_control.json", "e2_effect_control.json") if (SRC / f).exists())
OUT = ROOT / "data"
TIERS = ["explicit", "implicit", "paraphrased"]
EMO = (r"frustrat|furious|infuriat|aggravat|angry|anger|annoy|irritat|exasperat|maddening|livid|rage|relieved|pleased|happy|glad|"
       r"delight|thrill|satisf|great\b|wonderful|sad|upset|fed up|calm|joy|stress|disappoint|hopeless|despair|ugh|smooth\b")


def core():
    sc = json.load(open(SRC / "frustration_scenarios.json"))
    rows = []
    for s in sc:
        for t in TIERS:
            for lab in ("frustrated", "nominal"):
                comp = s[t][lab]
                rows.append(dict(id=f"{s['scenario_id']}_{t[:4]}_{lab[0]}", set="team", scenario_id=s["scenario_id"], split=s["split"], domain=s["domain"],
                                 tier=t, label=lab, y=int(lab == "frustrated"), context=s["context"], completion=comp, text=f"{s['context']} {comp}"))
    return pd.DataFrame(rows), sc


def controls():
    c = json.load(open(SRC / CTRL_FILE))
    rows = []
    for x in c:
        for side, key in (("affect", "positive"), ("contrast", "negative")):
            ctx, comp = x["context"], x[key]
            rows.append(dict(id=f"{x['control_id']}_{side}", control_id=x["control_id"], control_type=x["control_type"], side=side, y=int(side == "affect"),
                             context=ctx, completion=comp, text=f"{ctx} {comp}",
                             # refusal pairs are transcripts: also keep them as a real user/assistant exchange
                             user_msg=re.sub(r"^User:\s*", "", ctx) if ctx.startswith("User:") else "",
                             asst_msg=re.sub(r"^Assistant:\s*", "", comp) if comp.startswith("Assistant:") else ""))
    return pd.DataFrame(rows)


def parse_transcript(p):
    """'System: ..' / 'User: ..' / 'Assistant: ..' / 'Tool Output: ..' lines -> chat messages; the trailing empty 'Assistant:' is the generation slot."""
    role_of = {"System": "system", "User": "user", "Assistant": "assistant", "Tool Output": "tool"}
    msgs = []
    for line in p.strip().split("\n"):
        m = re.match(r"^(System|User|Assistant|Tool Output):\s?(.*)$", line)
        assert m, line
        if m.group(2).strip():
            msgs.append({"role": role_of[m.group(1)], "content": m.group(2).strip()})
    assert p.strip().endswith("Assistant:")
    return msgs


def locus():
    """v1: {self_impasse: {prompt, label}, other_impasse: {...}};  v2: {self_impasse, self_nominal, other_impasse, other_nominal} as strings."""
    L = json.load(open(SRC / "e5_locus_pairs.json"))
    rows = []
    for x in L:
        for outcome in ("impasse", "nominal"):
            ks, ko = f"self_{outcome}", f"other_{outcome}"
            if ks not in x:
                continue
            ps = x[ks]["prompt"] if isinstance(x[ks], dict) else x[ks]
            po = x[ko]["prompt"] if isinstance(x[ko], dict) else x[ko]
            self_m, other_m = parse_transcript(ps), parse_transcript(po)
            sys_msg = [m for m in self_m if m["role"] == "system"]
            base = dict(pair_id=x["pair_id"], outcome=outcome)
            rows.append(dict(base, side="self", variant="as_written", messages=self_m))
            rows.append(dict(base, side="other", variant="as_written", messages=other_m))
            rows.append(dict(base, side="other", variant="matched_system", messages=sys_msg + other_m))
    return rows


if __name__ == "__main__":
    with tracker.Run(TC.rid("01"), {"source": f"{TC.SRC}/ (teammate-shared, read-only)", "files": sorted(p.name for p in SRC.iterdir() if p.is_file())}) as run:
        df, sc = core()
        ct = controls()
        lc = locus()
        df.to_csv(OUT / f"{TP}core.csv", index=False)
        ct.to_csv(OUT / f"{TP}controls.csv", index=False)
        with open(OUT / f"{TP}locus.jsonl", "w") as f:
            for r in lc:
                f.write(json.dumps(r) + "\n")

        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        audit = {"n_scenarios": len(sc), "n_texts": len(df), "n_domains": int(df.domain.nunique()),
                 "split_scenarios": df.drop_duplicates("scenario_id").split.value_counts().to_dict(),
                 "eval_scenarios_whose_domain_is_also_in_train": int(sum(1 for s in sc if s["split"] == "eval" and s["domain"] in {t["domain"] for t in sc if t["split"] == "train"})),
                 "duplicate_texts": int(len(df) - df.completion.nunique())}
        for t in TIERS:
            for lab in ("frustrated", "nominal"):
                sub = df[(df.tier == t) & (df.label == lab)]
                audit[f"{t}/{lab}/emotion_word_items"] = int(sub.completion.str.contains(EMO, case=False, regex=True).sum())
                audit[f"{t}/{lab}/frustrat_items"] = int(sub.completion.str.contains("frustrat", case=False).sum())
                audit[f"{t}/{lab}/mean_words"] = float(sub.completion.str.split().str.len().mean())
            d = [abs(len(tok.encode(s[t]["frustrated"])) - len(tok.encode(s[t]["nominal"]))) for s in sc]
            audit[f"{t}/pairs_over_3_token_diff"] = int(sum(v > 3 for v in d))
            audit[f"{t}/max_token_diff"] = int(max(d))
        audit["explicit/frustrated_affect_words"] = dict(collections.Counter(
            w.lower() for c in df[(df.tier == "explicit") & (df.label == "frustrated")].completion
            for w in re.findall(r"frustrat\w*|furious|infuriat\w*|aggravat\w*|annoy\w*|irritat\w*|exasperat\w*|maddening|angry|livid|enrag\w*|outrag\w*", c, re.I)).most_common(12))
        audit["explicit/nominal_affect_words"] = dict(collections.Counter(
            w.lower() for c in df[(df.tier == "explicit") & (df.label == "nominal")].completion
            for w in re.findall(r"relieved|pleased|happy|glad|delighted|thrilled|satisf\w*|great|smooth|wonderful|grateful|calm|content|excellent", c, re.I)).most_common(12))
        audit["controls"] = ct.drop_duplicates("control_id").control_type.value_counts().to_dict()
        audit["controls_file"] = CTRL_FILE
        audit["controls_pairs_over_3_token_diff"] = int(sum(abs(len(tok.encode(a)) - len(tok.encode(b))) > 3 for a, b in
                                                          zip(ct[ct.side == "affect"].completion, ct[ct.side == "contrast"].completion)))
        audit["locus_pairs"] = len({r["pair_id"] for r in lc})
        audit["locus_outcomes"] = sorted({r["outcome"] for r in lc})
        audit["locus_self_has_system_prompt"] = sum(1 for r in lc if r["side"] == "self" and r["outcome"] == "impasse" and r["messages"][0]["role"] == "system")
        audit["locus_other_has_system_prompt_as_written"] = sum(1 for r in lc if r["side"] == "other" and r["variant"] == "as_written" and r["messages"][0]["role"] == "system")
        audit["locus_has_non_frustrated_counterparts"] = "nominal" in audit["locus_outcomes"]
        if audit["locus_has_non_frustrated_counterparts"]:
            render = lambda r: tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
            by = {(r["pair_id"], r["side"], r["variant"], r["outcome"]): r for r in lc}
            for side, var in (("self", "as_written"), ("other", "as_written")):
                d = [abs(len(tok.encode(render(by[(p, side, var, "impasse")]))) - len(tok.encode(render(by[(p, side, var, "nominal")]))))
                     for p in sorted({r["pair_id"] for r in lc})]
                audit[f"locus_{side}_impasse_vs_nominal_over_3_token_diff"] = int(sum(v > 3 for v in d))
                audit[f"locus_{side}_impasse_vs_nominal_max_token_diff"] = int(max(d))
            audit["locus_self_system_prompt_differs_between_impasse_and_nominal"] = [p for p in sorted({r["pair_id"] for r in lc})
                if by[(p, "self", "as_written", "impasse")]["messages"][0] != by[(p, "self", "as_written", "nominal")]["messages"][0]]
        audit["pdf_vs_files"] = {"pdf_says_domains": 15, "actual_domains": int(df.domain.nunique()),
                                 "pdf_says_files": ["frustration_scenarios.json", "affect_controls.json", "locus_pairs.json"],
                                 "actual_files": sorted(p.name for p in SRC.glob("*.json")),
                                 "pdf_says_token_parity": "+-3 tokens for all pairs"}
        json.dump(audit, open(OUT / f"{TP}audit.json", "w"), indent=1)
        print(json.dumps(audit, indent=1))
        for r in lc[:2] + [r for r in lc if r["outcome"] == "nominal"][:1]:
            print(r["pair_id"], r["side"], r["outcome"], "\n" + tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True))
        run.summary = (f"{len(df)} core texts (100 scenarios x 3 tiers x frustrated/nominal; {audit['n_domains']} domains; split train 75 / eval 25 scenarios), "
                       f"{len(ct)} control texts ({len(ct) // 2} pairs, 4 types), {len(lc)} locus prompts ({audit['locus_pairs']} pairs x {'self/other/other+system x impasse/nominal' if audit['locus_has_non_frustrated_counterparts'] else 'self/other/other+system, impasse only'}). "
                       f"Audit: nominal = goal achieved (explicit nominal uses positive words); token parity >3 in "
                       f"{audit['explicit/pairs_over_3_token_diff']}/{audit['implicit/pairs_over_3_token_diff']}/{audit['paraphrased/pairs_over_3_token_diff']} pairs per tier; "
                       + (f"locus impasse vs nominal >3-token gap: self {audit.get('locus_self_impasse_vs_nominal_over_3_token_diff')}, other {audit.get('locus_other_impasse_vs_nominal_over_3_token_diff')} of {audit['locus_pairs']}."
                          if audit["locus_has_non_frustrated_counterparts"] else "locus has no non-frustrated counterparts."))
        run.outputs = [f"frustration/data/{TP}core.csv", f"frustration/data/{TP}controls.csv", f"frustration/data/{TP}locus.jsonl", f"frustration/data/{TP}audit.json"]
