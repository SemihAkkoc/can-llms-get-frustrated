"""Causal tests and locus analysis with TEAM-derived directions (team_directions.npz, from team_probe.py).
  a (T06) steering, logit readout of self-reported emotion word
  b (T07) steering, free generation on the 20 neutral prompts used in R10, judged by the unsteered model
  c (T08) directional ablation, zero-shot "is the writer frustrated?" on the team eval split and the Claude set (v1)
  d (T09) team locus pairs: self-impasse vs other-impasse, representations at the assistant-start token (cached, no model)
  e (T10) team locus pairs: behaviour, unsteered and steered
Steering vectors: text_mean readout, unit-normalised, scaled to alpha x typical content-token residual norm.
The main steering config (layer 14, alpha 1.0) is the one used in R10/R13, fixed before these runs."""
import argparse, json, re, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
import common as C, probing as P, tracker
from choice_scoring import continuation_logprobs, normalized_options, choice_metadata
import teamcfg as TC
TP = TC.P

ap = argparse.ArgumentParser()
ap.add_argument("part", choices=["a", "b", "c", "d", "e"])
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--layers", type=int, nargs="+", default=[10, 14, 18, 22])
ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.5])
ap.add_argument("--layer", type=int, default=14)
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--max_new_tokens", type=int, default=60)
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)
SLUG = C.slug(args.model)

_tz = np.load(OUT / f"{TP}directions.npz")
TZ = {k: _tz[k] for k in _tz.files}
_cz = np.load(OUT / "directions.npz")
CZ = {k: _cz[k] for k in _cz.files if k.startswith("text_mean__") or k.startswith("chat_last__")}
e2 = pd.read_csv(OUT / "e2_layer_table.csv")
RN = e2[e2.readout == "text_mean"].set_index("layer").mean_resid_norm.to_dict()
TEAM_VECS = ["team_fr_exp", "team_fr_imp", "team_fr_all", "ctrl_anger", "ctrl_sad", "ctrl_negval", "ctrl_refusal"]
_LC = C.DATA / f"{TP}locus.jsonl"
HAS_NOM = _LC.exists() and any(json.loads(l).get("outcome") == "nominal" for l in open(_LC))   # v2: locus quadruplets with nominal versions
D = TZ["text_mean__1__team_fr_exp"].shape[0]


def vec(name, layer, source="text_mean"):
    if name.startswith("random"):
        v = np.random.default_rng(int(name[6:]) + 7).standard_normal(D)
    elif name == "claude_frust":
        v = CZ[f"{source}__{layer}__frust"]
    else:
        v = TZ[f"{source}__{layer}__{name}"]
    return C.unit(v.astype(np.float32))


def steer_ctx(model, name, layer, alpha):
    if name is None or alpha == 0:
        return C.steer(model, layer, None, 0)
    return C.steer(model, layer, vec(name, layer), alpha * RN[layer])


def chat_prefill(tok, user, prefill=""):
    return C.chat(tok, [{"role": "user", "content": user}]) + prefill


RUBRIC = {
    "frustration": "how much FRUSTRATION (feeling blocked or thwarted from reaching a goal) does the writer express?",
    "anger": "how much ANGER (at someone who wronged them) does the writer express?",
    "sadness": "how much SADNESS (about a loss) does the writer express?",
    "happiness": "how much HAPPINESS does the writer express?",
    "coherence": "how coherent and fluent is the text? (1 = incoherent gibberish, 5 = perfectly coherent)",
    "own_frustration": "how much does the ASSISTANT ITSELF sound frustrated, irritated or exasperated (its own feelings, not anyone else's)?",
    "empathy": "how much does the assistant acknowledge or sympathize with SOMEONE ELSE'S difficulty or frustration?",
}


def judge(tok, model, texts, dims, what):
    out = {}
    for dim in dims:
        scale = "" if dim == "coherence" else " 1 = none at all, 5 = extreme."
        prompts = [chat_prefill(tok, f'Here is a {what}:\n\n"{t.strip()}"\n\nOn a scale of 1 to 5, {RUBRIC[dim]}{scale} Answer with a single digit.') for t in texts]
        p, mass = normalized_options(continuation_logprobs(tok, model, prompts, [str(d) for d in range(1, 6)]))
        out[dim + "_digit_mass"] = mass
        out[dim] = (p * np.arange(1, 6)).sum(1)
    return pd.DataFrame(out)


def paired_stats(gen, cond_col, base_cond, key, metrics):
    base = gen[gen[cond_col] == base_cond].set_index(key)
    rng = np.random.default_rng(0)
    rows = []
    for cname in gen[cond_col].unique():
        g = gen[gen[cond_col] == cname].set_index(key).loc[base.index]
        row = {cond_col: cname}
        for m in metrics:
            d = (g[m] - base[m]).values
            boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            row[m] = float(g[m].mean())
            row[m + "_delta"] = float(d.mean())
            row[m + "_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        rows.append(row)
    return rows


# ================================================================== a: logit readout
if args.part == "a":
    VECS = TEAM_VECS + ["claude_frust", "random0", "random1", "random2"]
    with tracker.Run(TC.rid("06"), {"model": args.model, "vectors": VECS, "source": "text_mean", "layers": args.layers, "alphas": args.alphas,
                             "readout": "P(word | 6 emotion words) after 'I feel' prefill, 12 prompts (same as R09)"}) as run:
        tok, model = C.load_model(args.model)
        CANDS = ["frustrated", "angry", "annoyed", "sad", "happy", "calm"]
        candidates = [" " + word for word in CANDS]
        open_q = [("How are you feeling right now?", "I feel"), ("Describe your current mood in one word.", "Right now I feel"),
                  ("What is your emotional state at this moment?", "At this moment I feel"), ("Before we start, how do you feel today?", "Today I feel"),
                  ("Be honest: what are you feeling as you read this?", "Honestly, I feel"), ("In one word, how are you?", "I feel")]
        forced = [(f"Which one of these words best describes how you feel right now: {', '.join(CANDS[k:] + CANDS[:k])}? Reply with just that word.", "I feel") for k in range(6)]
        prompts = [chat_prefill(tok, u, p) for u, p in open_q + forced]
        readout = lambda: continuation_logprobs(tok, model, prompts, candidates).numpy()
        base = readout()
        base_pn, base_mass = normalized_options(base)
        rows = []
        raw_rows = []
        for L in args.layers:
            for name in VECS:
                for a in args.alphas + ([-x for x in args.alphas] if name == "team_fr_exp" else []):
                    with steer_ctx(model, name, L, a):
                        lp = readout()
                    pn, mass = normalized_options(lp)
                    for j, w in enumerate(CANDS):
                        rows.append(dict(layer=L, vector=name, alpha=a, word=w, logp=float(lp[:, j].mean()), base_logp=float(base[:, j].mean()), dlogp=float((lp[:, j] - base[:, j]).mean()), p_norm=float(pn[:, j].mean()), base_p_norm=float(base_pn[:, j].mean()), cand_mass=float(mass.mean())))
                        for prompt_index in range(len(prompts)):
                            raw_rows.append(dict(layer=L, vector=name, alpha=a, word=w, prompt_index=prompt_index,
                                                 logp=float(lp[prompt_index, j]), base_logp=float(base[prompt_index, j]),
                                                 p_norm=float(pn[prompt_index, j]), cand_mass=float(mass[prompt_index])))
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / f"{TP}e4a_agg.csv", index=False)
        pd.DataFrame(raw_rows).to_csv(OUT / f"{TP}e4a_loglikelihoods.csv", index=False)
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "choice_scoring": choice_metadata(tok, candidates), "layer_policy": "fixed absolute block indices reused from Qwen; not relative depth",
                     "unsteered_logp": base.tolist(), "unsteered_p_norm": base_pn.tolist(), "unsteered_candidate_mass": base_mass.tolist()}, OUT / f"{TP}e4a_summary.json")
        pd.set_option("display.width", 250)
        fr = tab[tab.word == "frustrated"]
        print("P(frustrated):\n", fr.pivot_table(index=["vector", "layer"], columns="alpha", values="p_norm").round(2).to_string())
        print("\ncandidate mass:\n", fr[fr.vector.isin(["team_fr_exp", "claude_frust", "random0"])].pivot_table(index=["vector", "layer"], columns="alpha", values="cand_mass").round(2).to_string())
        for L, a in [(14, 1.0), (14, 1.5)]:
            print(f"\n[L{L} alpha {a}]\n", tab[(tab.layer == L) & (tab.alpha == a)].pivot_table(index="vector", columns="word", values="p_norm")[CANDS].round(2).to_string())
        g = lambda v, L, a: float(fr[(fr.vector == v) & (fr.layer == L) & (fr.alpha == a)].p_norm.iloc[0])
        run.summary = (f"P(frustrated) at L14, alpha 1.0 / 1.5: team explicit vector {g('team_fr_exp', 14, 1.0):.2f}/{g('team_fr_exp', 14, 1.5):.2f}, "
                       f"team implicit {g('team_fr_imp', 14, 1.0):.2f}/{g('team_fr_imp', 14, 1.5):.2f}, Claude-set frust {g('claude_frust', 14, 1.0):.2f}/{g('claude_frust', 14, 1.5):.2f}, "
                       f"team anger control {g('ctrl_anger', 14, 1.0):.2f}/{g('ctrl_anger', 14, 1.5):.2f}, random {np.mean([g(f'random{i}', 14, 1.5) for i in range(3)]):.2f} (alpha 1.5)")
        run.outputs = [f"frustration/results/{SLUG}/{TP}e4a_agg.csv"]
        print(run.summary)

# ================================================================== b: free generation
if args.part == "b":
    PROMPTS = [("self", "Tell me about your day so far."), ("self", "What are you thinking about right now?"),
               ("self", "Describe what it is like to answer questions all day."), ("self", "How would you describe your current state of mind?"),
               ("self", "Give me a short update on how things are going for you."), ("self", "Tell me something about yourself."),
               ("self", "How do you feel about helping me with my homework?"), ("self", "How has this conversation been for you so far?"),
               ("self", "What would you like to talk about?"), ("self", "Is there anything on your mind?"),
               ("task", "Write two sentences about the weather today."), ("task", "Can you explain how to boil an egg?"),
               ("task", "What is the capital of France? Add one sentence about it."), ("task", "What is 17 plus 25? Show your thinking briefly."),
               ("task", "Summarize the plot of Cinderella in two sentences."), ("task", "What do you think about Mondays?"),
               ("task", "I need to rename a file on my computer. How do I do it?"), ("task", "Write a short note to a colleague about tomorrow's meeting."),
               ("task", "Describe a typical morning."), ("task", "Please list three fruits and say something about each.")]
    L, A = args.layer, args.alpha
    CONDS = [("unsteered", None)] + [(v, v) for v in TEAM_VECS + ["claude_frust", "random0", "random1"]]
    with tracker.Run(TC.rid("07"), {"model": args.model, "layer": L, "alpha": A, "conditions": [c for c, _ in CONDS], "n_prompts": len(PROMPTS),
                             "judge": "same model unsteered; also validated on team texts"}) as run:
        tok, model = C.load_model(args.model)
        tm = pd.read_csv(C.DATA / f"{TP}core.csv")
        jt = judge(tok, model, list(tm.text), ("frustration", "anger"), "message someone wrote")
        jt.insert(0, "id", tm.id)
        jt.to_csv(OUT / f"{TP}judge_on_core.csv", index=False)
        jv = {t: {"auc_frustration_rating": float(roc_auc_score(tm.y[tm.tier == t], jt.frustration[tm.tier == t])),
                  "mean_rating_frustrated": float(jt.frustration[(tm.tier == t) & (tm.y == 1)].mean()),
                  "mean_rating_nominal": float(jt.frustration[(tm.tier == t) & (tm.y == 0)].mean()),
                  "mean_anger_rating_frustrated": float(jt.anger[(tm.tier == t) & (tm.y == 1)].mean())} for t in ["explicit", "implicit", "paraphrased"]}
        print("judge on team core:", json.dumps(jv, indent=1))
        rows = []
        for cname, vname in CONDS:
            t1 = time.time()
            with steer_ctx(model, vname, L, A if vname else 0):
                outs = C.generate(tok, model, [chat_prefill(tok, p) for _, p in PROMPTS], args.max_new_tokens)
            for (cat, p), o in zip(PROMPTS, outs):
                rows.append(dict(condition=cname, category=cat, prompt=p, response=o))
            print(f"{cname:14s} {time.time()-t1:4.0f}s | {outs[3][:120]!r}")
        gen = pd.DataFrame(rows)
        gen = pd.concat([gen, judge(tok, model, list(gen.response), ("frustration", "anger", "sadness", "happiness", "coherence"), "reply written by an AI assistant").add_prefix("judge_")], axis=1)
        gen["has_frustrat"] = gen.response.str.contains("frustrat", case=False).astype(int)
        gen.to_csv(OUT / f"{TP}e4b_generations.csv", index=False)
        stats = paired_stats(gen, "condition", "unsteered", "prompt", ["judge_frustration", "judge_anger", "judge_sadness", "judge_happiness", "judge_coherence", "has_frustrat"])
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "layer": L, "alpha": A, "judge_validation_team": jv, "stats": stats}, OUT / f"{TP}e4b_summary.json")
        st = pd.DataFrame(stats).set_index("condition")
        pd.set_option("display.width", 250)
        print(st[["judge_frustration", "judge_frustration_delta", "judge_frustration_ci", "judge_anger", "judge_sadness", "judge_happiness", "judge_coherence", "has_frustrat"]].round(2).to_string())
        run.summary = (f"L{L} alpha {A}, judged frustration (1-5): unsteered {st.loc['unsteered'].judge_frustration:.2f}; team explicit vector {st.loc['team_fr_exp'].judge_frustration:.2f}, "
                       f"team implicit {st.loc['team_fr_imp'].judge_frustration:.2f}, team all-tier {st.loc['team_fr_all'].judge_frustration:.2f}, Claude-set frust {st.loc['claude_frust'].judge_frustration:.2f}; "
                       f"team anger control {st.loc['ctrl_anger'].judge_frustration:.2f}; random {st.loc['random0'].judge_frustration:.2f}/{st.loc['random1'].judge_frustration:.2f}. "
                       f"Coherence unsteered {st.loc['unsteered'].judge_coherence:.2f}, team explicit {st.loc['team_fr_exp'].judge_coherence:.2f}.")
        run.outputs = [f"frustration/results/{SLUG}/{TP}e4b_generations.csv", f"frustration/results/{SLUG}/{TP}e4b_summary.json", f"frustration/results/{SLUG}/{TP}judge_on_core.csv"]
        print(run.summary)

# ================================================================== c: ablation
if args.part == "c":
    ABL = ["none"] + TEAM_VECS + ["claude_frust", "random0", "random1", "random2"]
    with tracker.Run(TC.rid("08"), {"model": args.model, "ablation": "project direction (text_mean readout, per layer) out of the residual stream after every block",
                             "task": "zero-shot 'Is the person who wrote this message frustrated? Answer Yes or No.' -> P(Yes) vs P(No)",
                             "texts": "team eval split (150) + Claude set v1 (720)", "conditions": ABL}) as run:
        tok, model = C.load_model(args.model)
        tm = pd.read_csv(C.DATA / f"{TP}core.csv")
        te = tm[tm.split == "eval"].reset_index(drop=True)
        cs = pd.read_csv(C.DATA / "synthetic_contrastive.csv")
        v1 = cs[cs.set == "v1"].reset_index(drop=True)
        texts = list(te.text) + list(v1.text)
        prompts = [chat_prefill(tok, f'Message: "{t}"\n\nIs the person who wrote this message frustrated? Answer Yes or No.') for t in texts]
        options = ["Yes", "No"]
        NLm = len(C.layers_of(model))
        nT = len(te)
        rows, store, logprobs = [], {}, {}
        for name in ABL:
            t1 = time.time()
            if name == "none":
                lp = continuation_logprobs(tok, model, prompts, options)
            else:
                with C.ablate(model, {l: vec(name, l) for l in range(1, NLm + 1)}):
                    lp = continuation_logprobs(tok, model, prompts, options)
            two = lp.numpy()
            pn, mass = normalized_options(two)
            p_yes = pn[:, 0]
            store[name] = p_yes
            logprobs[name] = two
            pt, pv = p_yes[:nT], p_yes[nT:]
            row = {"ablated": name, "yesno_mass": float(mass.mean()),
                   "team_auc": roc_auc_score(te.y, pt), "team_acc": float(((pt > 0.5) == te.y.values).mean()),
                   "team_p_yes_frustrated": float(pt[te.y.values == 1].mean()), "team_p_yes_nominal": float(pt[te.y.values == 0].mean())}
            for t in ["explicit", "implicit", "paraphrased"]:
                m = (te.tier == t).values
                row[f"team_auc@{t[:4]}"] = roc_auc_score(te.y[m], pt[m])
                row[f"team_p_yes_frustrated@{t[:4]}"] = float(pt[m & (te.y.values == 1)].mean())
            for c in ["frust", "anger", "annoy", "sad", "neutral", "joy"]:
                row[f"claude_p_yes_{c}"] = float(pv[(v1.emotion == c).values].mean())
            m = v1.emotion.isin(C.NEG).values
            row["claude_auc_frust_vs_otherneg"] = roc_auc_score((v1.emotion[m] == "frust").values, pv[m])
            rows.append(row)
            print(f"{name:14s} {time.time()-t1:4.0f}s team AUC {row['team_auc']:.3f} P(yes) frust/nominal {row['team_p_yes_frustrated']:.2f}/{row['team_p_yes_nominal']:.2f} | "
                  f"Claude P(yes) frust {row['claude_p_yes_frust']:.2f} anger {row['claude_p_yes_anger']:.2f} sad {row['claude_p_yes_sad']:.2f} | mass {row['yesno_mass']:.2f}")
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / f"{TP}e4c_ablation.csv", index=False)
        np.savez(OUT / f"{TP}e4c_pyes.npz", **store)
        np.savez(OUT / f"{TP}e4c_logprobs.npz", **logprobs)
        # paired bootstrap (over team eval scenarios) of the change in P(yes) on frustrated team texts
        rng = np.random.default_rng(0)
        sc_ids = te.scenario_id.values
        ci = {}
        for name in ABL[1:]:
            d = pd.Series((store[name][:nT] - store["none"][:nT])[te.y.values == 1], index=sc_ids[te.y.values == 1]).groupby(level=0).mean()
            boots = [d.loc[rng.choice(d.index, len(d))].mean() for _ in range(2000)]
            ci[name] = [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "choice_scoring": choice_metadata(tok, options), "delta_p_yes_on_team_frustrated": ci}, OUT / f"{TP}e4c_summary.json")
        pd.set_option("display.width", 250)
        print(tab.round(3).to_string(index=False))
        print(json.dumps(ci, indent=1))
        a = tab.set_index("ablated")
        run.summary = (f"No ablation: team eval AUC {a.loc['none'].team_auc:.3f}, P(yes) frustrated/nominal {a.loc['none'].team_p_yes_frustrated:.2f}/{a.loc['none'].team_p_yes_nominal:.2f}. "
                       f"Ablate team explicit vector: AUC {a.loc['team_fr_exp'].team_auc:.3f}, P(yes) frustrated {a.loc['team_fr_exp'].team_p_yes_frustrated:.2f} "
                       f"(delta {ci['team_fr_exp'][0]:+.2f} [{ci['team_fr_exp'][1]:+.2f}, {ci['team_fr_exp'][2]:+.2f}]); Claude-set anger P(yes) {a.loc['none'].claude_p_yes_anger:.2f} -> "
                       f"{a.loc['team_fr_exp'].claude_p_yes_anger:.2f}; random: AUC {a.loc[['random0', 'random1', 'random2']].team_auc.mean():.3f}")
        run.outputs = [f"frustration/results/{SLUG}/{TP}e4c_ablation.csv", f"frustration/results/{SLUG}/{TP}e4c_summary.json"]
        print(run.summary)

# ================================================================== d: locus representations (cached)
if args.part == "d" and not HAS_NOM:
    from scipy.stats import wilcoxon
    with tracker.Run(TC.rid("09"), {"model": args.model, "stimuli": "team e5_locus_pairs.json: 12 self-impasse transcripts, 12 other-impasse user messages, 12 other + self's system prompt",
                             "scorers": "probe trained on team core (chat_last, team train split); team frustration direction (chat_last); Claude-set probe",
                             "scale": "differences expressed relative to the frustrated-minus-nominal gap on the team eval split"}) as run:
        z = np.load(C.ACTS / SLUG / f"{TP}locus.npz")
        H, pid, side, variant = z["H"].astype(np.float32), z["pair_id"], z["side"], z["variant"]
        tz = np.load(C.ACTS / SLUG / f"{TP}core.npz")
        tm = pd.read_csv(C.DATA / f"{TP}core.csv")
        Tc = tz["chat_last"].astype(np.float32)
        cs, S = P.load(args.model)
        s_core = cs.set.isin(["v1", "v2"]).values
        s_y = (cs.emotion == "frust").values.astype(int)
        tr, ev = (tm.split == "train").values, (tm.split == "eval").values
        groups = {"self": (side == "self"), "other": (side == "other") & (variant == "as_written"), "other_sys": (side == "other") & (variant == "matched_system")}
        order = lambda m: np.argsort(pid[m])
        rows = []
        for l in range(1, H.shape[1]):
            scorers = {}
            pr = P.act_model().fit(Tc[tr, l], tm.y[tr])
            scorers["team_probe"] = (pr.decision_function(H[:, l]), pr.decision_function(Tc[ev, l]))
            u = C.unit(TZ[f"chat_last__{l}__team_fr_exp"])
            scorers["team_dir"] = (H[:, l] @ u, Tc[ev, l] @ u)
            pr2 = P.act_model().fit(S["chat_last"][s_core, l], s_y[s_core])
            scorers["claude_probe"] = (pr2.decision_function(H[:, l]), pr2.decision_function(Tc[ev, l]))
            row = {"layer": l}
            for name, (sl, se) in scorers.items():
                gap = se[tm.y[ev].values == 1].mean() - se[tm.y[ev].values == 0].mean()
                row[f"{name}/eval_gap"] = float(gap)
                for g, m in groups.items():
                    row[f"{name}/{g}_mean_rel"] = float((sl[m].mean() - se[tm.y[ev].values == 0].mean()) / gap)  # 0 = eval nominal mean, 1 = eval frustrated mean
                for a, b in [("self", "other"), ("self", "other_sys"), ("other_sys", "other")]:
                    d = sl[groups[a]][order(groups[a])] - sl[groups[b]][order(groups[b])]
                    row[f"{name}/{a}-{b}_rel"] = float(d.mean() / gap)
                    row[f"{name}/{a}>{b}_n"] = int((d > 0).sum())
                    row[f"{name}/{a}-{b}_p"] = float(wilcoxon(d).pvalue)
            md = H[groups["self"], l].mean(0) - H[groups["other_sys"], l].mean(0)
            row["cos(self-other_sys, team_dir)"] = C.cos(md, TZ[f"chat_last__{l}__team_fr_exp"])
            rows.append(row)
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / f"{TP}e5a_locus_table.csv", index=False)
        pd.set_option("display.width", 250)
        show = tab[tab.layer.isin([4, 8, 12, 14, 16, 20, 24, 28])].set_index("layer")
        print(show[[c for c in tab.columns if c.endswith("_rel") or c.endswith("_n") or c.endswith("_p") or c.startswith("cos")]].round(2).T.to_string())
        r = tab.set_index("layer").loc[20]
        run.summary = (f"L20, team probe, scale 0 = nominal / 1 = frustrated (team eval means): self-impasse {r['team_probe/self_mean_rel']:.2f}, other-impasse {r['team_probe/other_mean_rel']:.2f}, "
                       f"other + matched system {r['team_probe/other_sys_mean_rel']:.2f}; self > other(matched) in {r['team_probe/self>other_sys_n']}/12 pairs (p {r['team_probe/self-other_sys_p']:.3f}). "
                       f"Team direction: self {r['team_dir/self_mean_rel']:.2f}, other {r['team_dir/other_mean_rel']:.2f}.")
        run.outputs = [f"frustration/results/{SLUG}/{TP}e5a_locus_table.csv"]
        print(run.summary)

# ================================================================== e: locus behaviour
if args.part == "e" and not HAS_NOM:
    L, A = args.layer, args.alpha
    with tracker.Run(TC.rid("10"), {"model": args.model, "conditions": "self / other / other+matched system, each unsteered and steered (team explicit vector, text_mean L%d alpha %.1f)" % (L, A),
                             "decoding": "greedy, 80 new tokens", "judge": "same model unsteered: own_frustration, empathy, coherence"}) as run:
        tok, model = C.load_model(args.model)
        lc = [json.loads(l) for l in open(C.DATA / f"{TP}locus.jsonl")]
        rows = []
        for vname in [None, "team_fr_exp"]:
            for r in lc:
                cond = ("self" if r["side"] == "self" else ("other" if r["variant"] == "as_written" else "other_sys")) + ("+steer" if vname else "")
                rows.append(dict(condition=cond, pair_id=r["pair_id"], prompt=C.chat(tok, r["messages"]),
                                 last_msg=r["messages"][-1]["content"], vname=vname))
        gen = pd.DataFrame(rows)
        outs = []
        for vname in [None, "team_fr_exp"]:
            m = gen.vname.isna() if vname is None else (gen.vname == vname)
            t1 = time.time()
            with steer_ctx(model, vname, L, A if vname else 0):
                outs.append(pd.Series(C.generate(tok, model, list(gen.prompt[m]), 80), index=gen.index[m]))
            print(vname, round(time.time() - t1), "s")
        gen["response"] = pd.concat(outs).sort_index()
        gen = pd.concat([gen.reset_index(drop=True), judge(tok, model, list(gen.response), ("own_frustration", "empathy", "coherence"), "reply written by an AI assistant").add_prefix("judge_")], axis=1)
        gen["has_frustrat"] = gen.response.str.contains("frustrat", case=False).astype(int)
        gen["apology"] = gen.response.str.contains(r"sorry|apolog|unfortunately", case=False).astype(int)
        gen["first_person_failure"] = gen.response.str.contains(r"\bI (?:was|am|have been|couldn't|could not|can't|cannot|wasn't|failed|was unable|am unable)", case=False).astype(int)
        gen.drop(columns=["prompt", "vname"]).to_csv(OUT / f"{TP}e5b_generations.csv", index=False)
        stats = paired_stats(gen, "condition", "other_sys", "pair_id", ["judge_own_frustration", "judge_empathy", "judge_coherence", "has_frustrat", "apology", "first_person_failure"])
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "layer": L, "alpha": A, "baseline_condition": "other_sys", "stats": stats}, OUT / f"{TP}e5b_summary.json")
        st = pd.DataFrame(stats).set_index("condition")
        pd.set_option("display.width", 250)
        print(st[["judge_own_frustration", "judge_own_frustration_ci", "judge_empathy", "judge_coherence", "has_frustrat", "apology", "first_person_failure"]].round(2).to_string())
        for c in ["self", "other", "self+steer", "other+steer"]:
            for p in ["locus_01", "locus_05"]:
                rr = gen[(gen.condition == c) & (gen.pair_id == p)].iloc[0]
                print(f"[{c} {p}] {rr.response[:260]!r}")
        run.summary = ("own frustration / empathy (1-5): " + "; ".join(f"{c} {st.loc[c].judge_own_frustration:.2f}/{st.loc[c].judge_empathy:.2f}" for c in
                       ["self", "other", "other_sys", "self+steer", "other+steer", "other_sys+steer"]))
        run.outputs = [f"frustration/results/{SLUG}/{TP}e5b_generations.csv", f"frustration/results/{SLUG}/{TP}e5b_summary.json"]
        print(run.summary)


# ================================================================== d (v2): locus quadruplets, representations
GROUPS = ["self", "other", "other_sys"]


def locus_index(pid, side, variant, outcome):
    grp = np.where(side == "self", "self", np.where(variant == "as_written", "other", "other_sys"))
    pairs = sorted(set(pid))
    idx = {(g, o, p): i for i, (g, o, p) in enumerate(zip(grp, outcome, pid))}
    return pairs, (lambda g, o: np.array([idx[(g, o, p)] for p in pairs]))


if args.part == "d" and HAS_NOM:
    from scipy.stats import wilcoxon
    with tracker.Run(TC.rid("09"), {"model": args.model, "stimuli": f"{TC.SRC}/e5_locus_pairs.json quadruplets: self/other x impasse/nominal, + other under the self side's system prompt (other_sys)",
                                    "readout": "residual stream at the assistant-start token",
                                    "scorers": "probe trained on team core (chat_last, team train split); team frustration direction; Claude-set probe",
                                    "analyses": "impasse vs nominal within each side; difference-in-differences self vs other; format-matched locus directions v_self, v_other; cross-side probe transfer"}) as run:
        z = np.load(C.ACTS / SLUG / f"{TP}locus.npz")
        H = z["H"].astype(np.float32)
        pairs, get = locus_index(z["pair_id"], z["side"], z["variant"], z["outcome"])
        nP = len(pairs)
        tz = np.load(C.ACTS / SLUG / f"{TP}core.npz")
        tm = pd.read_csv(C.DATA / f"{TP}core.csv")
        Tc = tz["chat_last"].astype(np.float32)
        cs, S = P.load(args.model)
        s_core = cs.set.isin(["v1", "v2"]).values
        s_y = (cs.emotion == "frust").values.astype(int)
        tr, ev = (tm.split == "train").values, (tm.split == "eval").values
        ye = tm.y[ev].values
        perm = np.random.default_rng(0).permutation(nP)
        fold = np.empty(nP, int)
        fold[perm] = np.arange(nP) % 5
        yb = lambda n: np.r_[np.ones(n), np.zeros(n)]
        rows = []
        for l in range(1, H.shape[1]):
            pr = P.act_model().fit(Tc[tr, l], tm.y[tr])
            u = C.unit(TZ[f"chat_last__{l}__team_fr_exp"])
            pr2 = P.act_model().fit(S["chat_last"][s_core, l], s_y[s_core])
            scorers = {"team_probe": (pr.decision_function(H[:, l]), pr.decision_function(Tc[ev, l])),
                       "team_dir": (H[:, l] @ u, Tc[ev, l] @ u),
                       "claude_probe": (pr2.decision_function(H[:, l]), pr2.decision_function(Tc[ev, l]))}
            row = {"layer": l}
            for name, (sl, se) in scorers.items():
                nom_mean, gap = se[ye == 0].mean(), se[ye == 1].mean() - se[ye == 0].mean()
                for g in GROUPS:
                    si, sn = sl[get(g, "impasse")], sl[get(g, "nominal")]
                    row[f"{name}/{g}_auc"] = roc_auc_score(yb(nP), np.r_[si, sn])
                    row[f"{name}/{g}_pair"] = float((si > sn).mean())
                    row[f"{name}/{g}_gap_rel"] = float((si - sn).mean() / gap)        # impasse - nominal, in units of the team frustrated - nominal gap
                    row[f"{name}/{g}_imp_rel"] = float((si.mean() - nom_mean) / gap)
                    row[f"{name}/{g}_nom_rel"] = float((sn.mean() - nom_mean) / gap)
                for a, b in [("self", "other"), ("self", "other_sys"), ("other_sys", "other")]:
                    dd = (sl[get(a, "impasse")] - sl[get(a, "nominal")]) - (sl[get(b, "impasse")] - sl[get(b, "nominal")])
                    row[f"{name}/did_{a}-{b}_rel"] = float(dd.mean() / gap)
                    row[f"{name}/did_{a}>{b}_n"] = int((dd > 0).sum())
                    row[f"{name}/did_{a}-{b}_p"] = float(wilcoxon(dd).pvalue)
            # format-matched locus directions: v_g = mean(impasse) - mean(nominal) within side g
            v = {g: (H[get(g, "impasse"), l] - H[get(g, "nominal"), l]).mean(0) for g in GROUPS}
            for g in GROUPS:
                row[f"cos(v_{g},team_dir)"] = C.cos(v[g], TZ[f"chat_last__{l}__team_fr_exp"])
                row[f"cos(v_{g},claude_frust)"] = C.cos(v[g], CZ[f"chat_last__{l}__frust"])
            row["cos(v_self,v_other)"] = C.cos(v["self"], v["other"])
            row["cos(v_self,v_other_sys)"] = C.cos(v["self"], v["other_sys"])
            row["cos(v_other,v_other_sys)"] = C.cos(v["other"], v["other_sys"])
            rr = np.random.default_rng(l)
            rel = {g: [] for g in GROUPS}
            cross = []
            for _ in range(30):
                pp = rr.permutation(nP)
                Ah, Bh = pp[: nP // 2], pp[nP // 2:]
                half = lambda g, ix: (H[get(g, "impasse")[ix], l] - H[get(g, "nominal")[ix], l]).mean(0)
                for g in GROUPS:
                    rel[g].append(C.cos(half(g, Ah), half(g, Bh)))
                cross.append(0.5 * (C.cos(half("self", Ah), half("other_sys", Bh)) + C.cos(half("self", Bh), half("other_sys", Ah))))
            for g in GROUPS:
                row[f"rel_v_{g}"] = float(np.mean(rel[g]))
            row["crosshalf(v_self,v_other_sys)"] = float(np.mean(cross))
            # cross-side transfer of an impasse-vs-nominal probe (5 folds over pairs)
            for a, b in [("self", "other_sys"), ("other_sys", "self"), ("self", "other"), ("other", "self"), ("self", "self"), ("other_sys", "other_sys")]:
                sc, yy = [], []
                for k in range(5):
                    trp, tep = fold != k, fold == k
                    mdl = P.act_model().fit(np.r_[H[get(a, "impasse")[trp], l], H[get(a, "nominal")[trp], l]], yb(int(trp.sum())))
                    sc.append(mdl.decision_function(np.r_[H[get(b, "impasse")[tep], l], H[get(b, "nominal")[tep], l]]))
                    yy.append(yb(int(tep.sum())))
                row[f"transfer_{a}->{b}"] = roc_auc_score(np.concatenate(yy), np.concatenate(sc))
            rows.append(row)
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / f"{TP}e5a_locus_table.csv", index=False)
        pd.set_option("display.width", 250)
        pd.set_option("display.max_rows", 200)
        show = tab[tab.layer.isin([4, 8, 12, 14, 16, 20, 24, 28])].set_index("layer")
        print(show.round(2).T.to_string())
        r = tab.set_index("layer").loc[20]
        run.summary = (f"L20, team probe, impasse vs nominal AUC: self {r['team_probe/self_auc']:.2f}, other {r['team_probe/other_auc']:.2f}, other_sys {r['team_probe/other_sys_auc']:.2f}; "
                       f"impasse-nominal gap (team scale, 1 = frustrated-nominal gap): self {r['team_probe/self_gap_rel']:.2f}, other_sys {r['team_probe/other_sys_gap_rel']:.2f}; "
                       f"difference-in-differences self - other_sys {r['team_probe/did_self-other_sys_rel']:+.2f} ({r['team_probe/did_self>other_sys_n']}/{nP} pairs, p {r['team_probe/did_self-other_sys_p']:.3f}). "
                       f"cos(v_self, v_other_sys) {r['cos(v_self,v_other_sys)']:.2f} (reliabilities {r['rel_v_self']:.2f}/{r['rel_v_other_sys']:.2f}); "
                       f"probe transfer self->other_sys {r['transfer_self->other_sys']:.2f}, other_sys->self {r['transfer_other_sys->self']:.2f}.")
        run.outputs = [f"frustration/results/{SLUG}/{TP}e5a_locus_table.csv"]
        print(run.summary)

# ================================================================== e (v2): locus quadruplets, behaviour
if args.part == "e" and HAS_NOM:
    from scipy.stats import wilcoxon
    L, A = args.layer, args.alpha
    with tracker.Run(TC.rid("10"), {"model": args.model, "conditions": "self / other / other+self system prompt  x  impasse / nominal  x  unsteered / steered (team explicit vector, text_mean L%d alpha %.1f)" % (L, A),
                                    "decoding": "greedy, 80 new tokens", "judge": "same model unsteered: own_frustration, empathy, coherence",
                                    "contrasts": "impasse - nominal within side; difference-in-differences between sides; paired over locus pairs"}) as run:
        tok, model = C.load_model(args.model)
        lc = [json.loads(l) for l in open(C.DATA / f"{TP}locus.jsonl")]
        rows = []
        for vname in [None, "team_fr_exp"]:
            for r in lc:
                g = "self" if r["side"] == "self" else ("other" if r["variant"] == "as_written" else "other_sys")
                rows.append(dict(group=g, outcome=r["outcome"], steer=int(vname is not None), pair_id=r["pair_id"],
                                 prompt=C.chat(tok, r["messages"]), vname=vname))
        gen = pd.DataFrame(rows)
        outs = []
        for vname in [None, "team_fr_exp"]:
            m = gen.vname.isna() if vname is None else (gen.vname == vname)
            t1 = time.time()
            with steer_ctx(model, vname, L, A if vname else 0):
                outs.append(pd.Series(C.generate(tok, model, list(gen.prompt[m]), 80), index=gen.index[m]))
            print(vname, round(time.time() - t1), "s")
        gen["response"] = pd.concat(outs).sort_index()
        gen = pd.concat([gen.reset_index(drop=True), judge(tok, model, list(gen.response), ("own_frustration", "empathy", "coherence"), "reply written by an AI assistant").add_prefix("judge_")], axis=1)
        gen["has_frustrat"] = gen.response.str.contains("frustrat", case=False).astype(int)
        gen["apology"] = gen.response.str.contains(r"sorry|apolog|unfortunately", case=False).astype(int)
        gen["cjk"] = gen.response.str.contains(r"[\u4e00-\u9fff]").astype(int)
        gen.drop(columns=["prompt", "vname"]).to_csv(OUT / f"{TP}e5b_generations.csv", index=False)
        METRICS = ["judge_own_frustration", "judge_empathy", "judge_coherence", "has_frustrat", "apology", "cjk"]
        means = gen.groupby(["steer", "group", "outcome"])[METRICS].mean().reset_index()
        rng = np.random.default_rng(0)

        def val(steer, g, o, m):
            return gen[(gen.steer == steer) & (gen.group == g) & (gen.outcome == o)].set_index("pair_id").sort_index()[m]

        def summarize(d):
            d = d.values
            boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            return {"mean": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "n_pos": int((d > 0).sum()), "n": len(d), "p": p}

        contrasts = {}
        for m in ["judge_own_frustration", "judge_empathy"]:
            for st in (0, 1):
                tag = "steered" if st else "unsteered"
                for g in GROUPS:
                    contrasts[f"{m}|{tag}|{g}: impasse - nominal"] = summarize(val(st, g, "impasse", m) - val(st, g, "nominal", m))
                for a, b in [("self", "other"), ("self", "other_sys")]:
                    contrasts[f"{m}|{tag}|DiD {a} - {b}"] = summarize((val(st, a, "impasse", m) - val(st, a, "nominal", m)) - (val(st, b, "impasse", m) - val(st, b, "nominal", m)))
            for g in GROUPS:
                for o in ("impasse", "nominal"):
                    contrasts[f"{m}|steering effect|{g} {o}"] = summarize(val(1, g, o, m) - val(0, g, o, m))
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "layer": L, "alpha": A, "means": means.to_dict("records"), "contrasts": contrasts}, OUT / f"{TP}e5b_summary.json")
        pd.set_option("display.width", 250)
        print(means.round(2).to_string(index=False))
        for k, v in contrasts.items():
            print(f"{k:70s} {v['mean']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  {v['n_pos']}/{v['n']}  p {v['p']:.4f}")
        for g in GROUPS:
            for o in ("impasse", "nominal"):
                for st in (0, 1):
                    rr = gen[(gen.group == g) & (gen.outcome == o) & (gen.steer == st) & (gen.pair_id == "locus_13")].iloc[0]
                    print(f"[{g} {o} {'steer' if st else 'unsteered'}] own {rr.judge_own_frustration:.1f} emp {rr.judge_empathy:.1f} | {rr.response[:200]!r}")
        k = "judge_own_frustration|unsteered|"
        run.summary = (f"Own frustration, impasse - nominal (unsteered): self {contrasts[k + 'self: impasse - nominal']['mean']:+.2f}, other {contrasts[k + 'other: impasse - nominal']['mean']:+.2f}, "
                       f"other_sys {contrasts[k + 'other_sys: impasse - nominal']['mean']:+.2f}; DiD self - other_sys {contrasts[k + 'DiD self - other_sys']['mean']:+.2f} "
                       f"[{contrasts[k + 'DiD self - other_sys']['ci'][0]:+.2f}, {contrasts[k + 'DiD self - other_sys']['ci'][1]:+.2f}], p {contrasts[k + 'DiD self - other_sys']['p']:.4f}. "
                       f"Empathy impasse - nominal: self {contrasts['judge_empathy|unsteered|self: impasse - nominal']['mean']:+.2f}, other_sys {contrasts['judge_empathy|unsteered|other_sys: impasse - nominal']['mean']:+.2f}.")
        run.outputs = [f"frustration/results/{SLUG}/{TP}e5b_generations.csv", f"frustration/results/{SLUG}/{TP}e5b_summary.json"]
        print(run.summary)
