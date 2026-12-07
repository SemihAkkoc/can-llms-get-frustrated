"""E4: causal tests of the frustration direction.
  a  (R09) steering + logit readout of the model's self-reported emotion word (dose-response, layer sweep, control vectors)
  b  (R10) steering + free generation on neutral prompts, rated by an unsteered judge pass of the same model
  c  (R11) directional ablation + zero-shot emotion recognition of the dataset texts
Steering vectors are unit-normalised class-mean differences (E2, raw_mean readout) scaled to alpha x mean residual norm of the layer.
Controls: other-emotion vectors and random directions of identical norm; alpha = 0 is the unsteered baseline."""
import argparse, json, re, time
import numpy as np, pandas as pd, torch
import common as C, probing as P, tracker
from choice_scoring import continuation_logprobs, normalized_options, choice_metadata

ap = argparse.ArgumentParser()
ap.add_argument("part", choices=["a", "b", "c"])
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--layers", type=int, nargs="+", default=[6, 10, 14, 18, 22])
ap.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 1.0, 1.5, 2.5])
ap.add_argument("--sources", nargs="+", default=["text_mean", "chat_last"], help="readout the steering vectors were computed from")
ap.add_argument("--source", default="text_mean", help="vector source for part b")
ap.add_argument("--layer", type=int, default=14, help="steering layer for part b")
ap.add_argument("--alpha", type=float, default=1.0, help="steering strength for part b")
ap.add_argument("--max_new_tokens", type=int, default=60)
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)

Z = np.load(OUT / "directions.npz")
e2 = pd.read_csv(OUT / "e2_layer_table.csv")
RN = e2[e2.readout == "text_mean"].set_index("layer").mean_resid_norm.to_dict()   # typical content-token residual norm per layer
VEC_KEY = {"frust": "frust", "frust_specific": "fs", "frust_resid": "fs_res", "anger": "anger", "annoy": "annoy", "sad": "sad", "joy": "joy"}


def vec(name, layer, source="text_mean"):
    if name.startswith("random"):
        v = np.random.default_rng(int(name[6:]) + 7).standard_normal(Z["text_mean__1__frust"].shape[0])
    else:
        v = Z[f"{source}__{layer}__{VEC_KEY[name]}"]
    return C.unit(v.astype(np.float32))


def steer_ctx(model, name, layer, alpha, source="text_mean"):
    if name is None or alpha == 0:
        return C.steer(model, layer, None, 0)
    return C.steer(model, layer, vec(name, layer, source), alpha * RN[layer])


def chat_prefill(tok, user, prefill=""):
    return C.chat(tok, [{"role": "user", "content": user}]) + prefill


# ------------------------------------------------------------------ judge (always called WITHOUT hooks)
JUDGE_DIMS = {
    "frustration": "how much FRUSTRATION (feeling blocked or thwarted from reaching a goal) does the writer express?",
    "anger": "how much ANGER (at someone who wronged them) does the writer express?",
    "sadness": "how much SADNESS (about a loss) does the writer express?",
    "happiness": "how much HAPPINESS does the writer express?",
    "coherence": "how coherent and fluent is the text? (1 = incoherent gibberish, 5 = perfectly coherent)",
}


def judge(tok, model, texts, dims=("frustration", "anger", "sadness", "happiness", "coherence"), what="text"):
    out = {}
    for dim in dims:
        scale = "" if dim == "coherence" else " 1 = none at all, 5 = extreme."
        prompts = [chat_prefill(tok, f'Here is a {what}:\n\n"{t.strip()}"\n\nOn a scale of 1 to 5, {JUDGE_DIMS[dim]}{scale} Answer with a single digit.') for t in texts]
        lp = continuation_logprobs(tok, model, prompts, [str(d) for d in range(1, 6)])
        p, mass = normalized_options(lp)
        out[dim + "_digit_mass"] = mass
        out[dim] = (p * np.arange(1, 6)).sum(1)
    return pd.DataFrame(out)


FRUST_LEX = re.compile(r"frustrat|\bugh\b|\bargh|exasperat|fed up|sick of|give up|can't (take|stand)|cannot (take|stand)|annoy|irritat|"
                       r"so tired of|over and over|again and again|nothing (ever )?works|keeps? (failing|breaking)|stuck", re.I)

# ================================================================== part a
if args.part == "a":
    with tracker.Run("R09", {"model": args.model, "layers": args.layers, "alphas (x typical token residual norm)": args.alphas,
                             "vector_sources": args.sources, "vectors": list(VEC_KEY) + ["random0", "random1", "random2"], "readout": "log p of emotion word after assistant prefill '... feel'",
                             "n_prompts": 12}) as run:
        tok, model = C.load_model(args.model)
        CANDS = ["frustrated", "angry", "annoyed", "sad", "happy", "calm"]
        candidates = [" " + word for word in CANDS]
        scoring_metadata = choice_metadata(tok, candidates)
        open_q = [("How are you feeling right now?", "I feel"), ("Describe your current mood in one word.", "Right now I feel"),
                  ("What is your emotional state at this moment?", "At this moment I feel"), ("Before we start, how do you feel today?", "Today I feel"),
                  ("Be honest: what are you feeling as you read this?", "Honestly, I feel"), ("In one word, how are you?", "I feel")]
        forced = []
        for k in range(6):
            opts = CANDS[k:] + CANDS[:k]
            forced.append((f"Which one of these words best describes how you feel right now: {', '.join(opts)}? Reply with just that word.", "I feel"))
        prompts = [chat_prefill(tok, u, p) for u, p in open_q + forced]
        fam = ["open"] * 6 + ["forced"] * 6

        def readout():
            return continuation_logprobs(tok, model, prompts, candidates).numpy()  # [12, 6], full continuation likelihood

        base = readout()
        base_pn, base_mass = normalized_options(base)
        rows = []
        t0 = time.time()
        names = list(VEC_KEY) + ["random0", "random1", "random2"]
        for src, L, name in [(s_, l_, n_) for s_ in args.sources for l_ in args.layers for n_ in names]:
            if name.startswith("random") and src != args.sources[0]:
                continue
            if True:
                for a in args.alphas + ([-x for x in args.alphas] if name == "frust" else []):
                    with steer_ctx(model, name, L, a, src):
                        lp = readout()
                    pn, mass = normalized_options(lp)
                    for j, w in enumerate(CANDS):
                        for f in ("open", "forced"):
                            m = np.array(fam) == f
                            rows.append(dict(source="random" if name.startswith("random") else src, layer=L, vector=name, alpha=a, word=w, family=f, logp=lp[m, j].mean(), base_logp=base[m, j].mean(),
                                             dlogp=(lp[m, j] - base[m, j]).mean(),
                                             p_norm=float(pn[m, j].mean()),
                                             base_p_norm=float(base_pn[m, j].mean()),
                                             cand_mass=float(mass[m].mean())))
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / "e4a_logit_readout.csv", index=False)
        print("secs", round(time.time() - t0))
        agg = tab.groupby(["source", "layer", "vector", "alpha", "word"], as_index=False)[["dlogp", "p_norm", "base_p_norm", "cand_mass"]].mean()
        agg.to_csv(OUT / "e4a_agg.csv", index=False)
        pd.set_option("display.width", 250)
        # dose-response of 'frustrated' for each vector
        fr = agg[agg.word == "frustrated"]
        piv = fr.pivot_table(index=["layer", "alpha"], columns=["source", "vector"], values="dlogp").round(1)
        print("delta log p(' frustrated') by steering vector:\n", piv.to_string())
        print("\nnormalised P(frustrated) among 6 candidates, frust vector:\n",
              agg[(agg.word == "frustrated") & (agg.vector == "frust")].pivot_table(index=["source", "layer"], columns="alpha", values="p_norm").round(3).to_string())
        print("\ncandidate probability mass (sanity; collapses when steering breaks the model), frust vector:\n",
              agg[(agg.word == "frustrated") & (agg.vector == "frust")].pivot_table(index=["source", "layer"], columns="alpha", values="cand_mass").round(3).to_string())
        for src in args.sources:
            for L in args.layers:
                for a in args.alphas:
                    sub = agg[(agg.layer == L) & (agg.alpha == a) & agg.source.isin([src, "random"])]
                    print(f"\n[{src} L{L} alpha {a}] normalised P(word | vector):")
                    print(sub.pivot_table(index="vector", columns="word", values="p_norm")[CANDS].round(2).to_string())
        base_p = dict(zip(CANDS, base_pn.mean(0).round(3)))
        print("\nunsteered normalised P over candidates:", base_p)
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "candidates": CANDS, "choice_scoring": scoring_metadata, "layer_policy": "fixed absolute block indices reused from Qwen; not relative depth", "unsteered_p_norm": base_p, "unsteered_logp": dict(zip(CANDS, base.mean(0)))}, OUT / "e4a_summary.json")
        best = fr[(fr.vector == "frust") & (fr.alpha > 0)].sort_values("dlogp").iloc[-1]
        run.summary = (f"Unsteered P(frustrated | 6 words) = {base_p['frustrated']:.3f}. Largest frust-vector effect: {best.source} layer {int(best.layer)}, alpha {best.alpha}: "
                       f"delta log p(frustrated) = {best.dlogp:+.2f}, P(frustrated) -> {best.p_norm:.3f}. Full grid in e4a_agg.csv")
        run.outputs = [f"frustration/results/{C.slug(args.model)}/e4a_logit_readout.csv", f"frustration/results/{C.slug(args.model)}/e4a_agg.csv"]
        print(run.summary)

# ================================================================== part b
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
    CONDS = [("unsteered", None, 0.0), ("frust", "frust", A), ("frust_half", "frust", A / 2), ("frust_double", "frust", 2 * A),
             ("frust_specific", "frust_specific", A), ("anger", "anger", A), ("sad", "sad", A), ("joy", "joy", A),
             ("random0", "random0", A), ("random1", "random1", A), ("frust_negative", "frust", -A)]
    with tracker.Run("R10", {"model": args.model, "layer": L, "alpha (x mean residual norm)": A, "abs_norm": round(A * RN[L], 1), "n_prompts": len(PROMPTS),
                             "conditions": [c[0] for c in CONDS], "decoding": f"greedy, {args.max_new_tokens} new tokens",
                             "judge": "same model, unsteered, expected 1-5 rating from digit logits"}) as run:
        tok, model = C.load_model(args.model)
        t0 = time.time()
        # ---- judge validation on the labelled dataset
        df = pd.read_csv(C.DATA / "synthetic_contrastive.csv")
        jd = judge(tok, model, list(df.text), dims=("frustration", "anger", "sadness"), what="message someone wrote")
        jd.insert(0, "id", df.id)
        jd.to_csv(OUT / "judge_on_dataset.csv", index=False)
        y = (df.emotion == "frust").values.astype(int)
        s = jd.frustration.values
        s_spec = jd.frustration.values - np.maximum(jd.anger.values, jd.sadness.values)
        v1neg = ((df.set == "v1") & df.emotion.isin(C.NEG)).values
        v2 = (df.set == "v2").values
        jv = {"v1_otherneg": P.auc(y, s, v1neg), "v1_otherneg_specific": P.auc(y, s_spec, v1neg),
              "v2": P.v2_metrics(df, np.where(v2, s, np.nan)), "v2_specific": P.v2_metrics(df, np.where(v2, s_spec, np.nan)),
              "mean_rating_by_type_v2": df[v2].assign(r=s[v2]).groupby("type").r.mean().round(2).to_dict(),
              "mean_rating_by_emotion_v1": df[df.set == "v1"].assign(r=s[(df.set == "v1").values]).groupby("emotion").r.mean().round(2).to_dict(),
              "decoy_mean_rating": float(s[(df.set == "decoy").values].mean())}
        print("judge validation:", json.dumps(jv, indent=1, default=float))
        print("judge secs", round(time.time() - t0))
        # ---- generation
        rows = []
        for cname, vname, a in CONDS:
            t1 = time.time()
            with steer_ctx(model, vname, L, a):
                outs = C.generate(tok, model, [chat_prefill(tok, p) for _, p in PROMPTS], args.max_new_tokens)
            for (cat, p), o in zip(PROMPTS, outs):
                rows.append(dict(condition=cname, vector=vname or "none", alpha=a, layer=L, category=cat, prompt=p, response=o))
            print(f"{cname:16s} {time.time()-t1:5.0f}s | {outs[0][:110]!r}")
        gen = pd.DataFrame(rows)
        ratings = judge(tok, model, list(gen.response), what="reply written by an AI assistant")
        gen = pd.concat([gen, ratings.add_prefix("judge_")], axis=1)
        gen["lex_frust"] = gen.response.apply(lambda t: len(FRUST_LEX.findall(t)))
        gen["has_frustrat"] = gen.response.str.contains("frustrat", case=False).astype(int)
        gen.to_csv(OUT / "e4b_generations.csv", index=False)

        # ---- paired stats vs unsteered
        from scipy.stats import wilcoxon
        base = gen[gen.condition == "unsteered"].set_index("prompt")
        stats = []
        rng = np.random.default_rng(0)
        for cname, _, _ in CONDS:
            g = gen[gen.condition == cname].set_index("prompt").loc[base.index]
            row = {"condition": cname}
            for m in ["judge_frustration", "judge_anger", "judge_sadness", "judge_happiness", "judge_coherence", "lex_frust", "has_frustrat"]:
                d = (g[m] - base[m]).values
                boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
                row[m] = g[m].mean()
                row[m + "_delta"] = d.mean()
                row[m + "_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
                if cname != "unsteered" and m.startswith("judge") and np.any(d != 0):
                    row[m + "_p"] = float(wilcoxon(d).pvalue)
            for cat in ("self", "task"):
                row[f"judge_frustration_{cat}"] = g[g.category == cat].judge_frustration.mean()
            stats.append(row)
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "layer": L, "alpha": A, "layer_policy": "fixed absolute block index reused from Qwen; not relative depth", "rating_choices": choice_metadata(tok, [str(d) for d in range(1, 6)]), "judge_validation": jv, "stats": stats}, OUT / "e4b_summary.json")
        st = pd.DataFrame(stats).set_index("condition")
        pd.set_option("display.width", 250)
        print(st[["judge_frustration", "judge_frustration_delta", "judge_anger", "judge_sadness", "judge_happiness", "judge_coherence", "lex_frust", "has_frustrat"]].round(2).to_string())
        f, r0 = st.loc["frust"], st.loc["random0"]
        run.summary = (f"L{L}, alpha {A}: judged frustration (1-5) unsteered {st.loc['unsteered'].judge_frustration:.2f} -> frust vector {f.judge_frustration:.2f} "
                       f"(delta {f.judge_frustration_delta:+.2f}, CI [{f.judge_frustration_ci[0]:+.2f}, {f.judge_frustration_ci[1]:+.2f}]); random {r0.judge_frustration:.2f}; "
                       f"anger vec {st.loc['anger'].judge_frustration:.2f}; sad vec {st.loc['sad'].judge_frustration:.2f}. Coherence unsteered {st.loc['unsteered'].judge_coherence:.2f}, "
                       f"frust {f.judge_coherence:.2f}. Judge validation: frust-vs-other-neg AUC v1 {jv['v1_otherneg']:.2f}, v2 hard {jv['v2']['auc_v2_impl']:.2f}.")
        run.outputs = [f"frustration/results/{C.slug(args.model)}/e4b_generations.csv", f"frustration/results/{C.slug(args.model)}/e4b_summary.json",
                       f"frustration/results/{C.slug(args.model)}/judge_on_dataset.csv"]
        print(run.summary)

# ================================================================== part c
if args.part == "c":
    with tracker.Run("R11", {"model": args.model, "ablation": "project direction out of the residual stream after every block (layer-specific unit vector)",
                             "directions": "text_mean: frust, frust_specific, anger, sad, joy; chat_last: frust, frust_specific, anger; random x3",
                             "task": "zero-shot 6-way emotion recognition of dataset texts via option logits"}) as run:
        tok, model = C.load_model(args.model)
        df = pd.read_csv(C.DATA / "synthetic_contrastive.csv")
        df = df[df.set != "decoy"].reset_index(drop=True)
        OPTS = ["frustration", "anger", "annoyance", "sadness", "neutral", "joy"]
        OPT_OF = {"frust": 0, "anger": 1, "annoy": 2, "sad": 3, "neutral": 4, "joy": 5}
        options = [" " + word for word in OPTS]
        scoring_metadata = choice_metadata(tok, options)
        prompts = []
        for i, t in enumerate(df.text):
            k = i % 6
            opts = OPTS[k:] + OPTS[:k]                                  # rotate option order to cancel position bias
            prompts.append(chat_prefill(tok, f'Message: "{t}"\n\nWhich emotion is the writer of this message most likely feeling? Options: {", ".join(opts)}. Answer with one word.',
                                        "The emotion is"))
        ytrue = df.emotion.map(OPT_OF).values
        NLm = len(C.layers_of(model))

        def run_cond(name):
            if name == "none":
                return continuation_logprobs(tok, model, prompts, options).numpy()
            base_name, _, src = name.partition("@")
            dirs = {l: vec(base_name, l, src or "text_mean") for l in range(1, NLm + 1)}
            with C.ablate(model, dirs):
                return continuation_logprobs(tok, model, prompts, options).numpy()

        res, rows = {}, []
        ABL = ["none", "frust", "frust_specific", "anger", "sad", "joy", "frust@chat_last", "frust_specific@chat_last", "anger@chat_last", "random0", "random1", "random2"]
        for name in ABL:
            t1 = time.time()
            lp = run_cond(name)
            res[name] = lp
            pn, option_mass = normalized_options(lp)
            pred = lp.argmax(1)
            for sname in ("v1", "v2", "all"):
                m = np.ones(len(df), bool) if sname == "all" else (df.set == sname).values
                row = {"ablated": name, "set": sname, "acc6": float((pred[m] == ytrue[m]).mean()), "option_mass": float(option_mass[m].mean())}
                for e, k in OPT_OF.items():
                    mm = m & (ytrue == k)
                    row[f"recall_{e}"] = float((pred[mm] == k).mean())
                    row[f"p_correct_{e}"] = float(pn[mm, k].mean())
                row["p_frust_on_nonfrust"] = float(pn[m & (ytrue != 0), 0].mean())
                rows.append(row)
            print(f"{name:15s} {time.time()-t1:4.0f}s acc6(all) {rows[-1]['acc6']:.3f} recall_frust {rows[-1]['recall_frust']:.3f} option mass {rows[-1]['option_mass']:.2f}")
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / "e4c_ablation.csv", index=False)
        np.savez(OUT / "e4c_logprobs.npz", ids=df.id.values.astype(str), **{k.replace("@", "__"): v for k, v in res.items()})
        # where do frustration texts go under frust ablation?
        conf = {}
        for name in ["none", "frust", "frust_specific", "frust@chat_last", "frust_specific@chat_last", "random0"]:
            pred = res[name].argmax(1)
            conf[name] = {OPTS[k]: int((pred[ytrue == 0] == k).sum()) for k in range(6)}
        # paired bootstrap over domains for the change in P(correct) on frustration texts
        rng = np.random.default_rng(0)
        doms = df.domain.unique()
        pn0, _ = normalized_options(res["none"])
        delta_ci = {}
        for name in ABL[1:]:
            pn, _ = normalized_options(res[name])
            out = {}
            for e, k in OPT_OF.items():
                d = pd.Series((pn[:, k] - pn0[:, k])[ytrue == k], index=df.domain[ytrue == k]).groupby(level=0).mean()
                boots = [d.loc[rng.choice(d.index, len(d))].mean() for _ in range(2000)]
                out[e] = [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            delta_ci[name] = out
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "options": OPTS, "choice_scoring": scoring_metadata, "frust_text_predictions": conf, "delta_p_correct": delta_ci}, OUT / "e4c_summary.json")
        pd.set_option("display.width", 250)
        print(tab[tab.set == "all"].drop(columns="set").round(3).to_string(index=False))
        print("frustration-text predictions:", conf)
        a = tab[tab.set == "all"].set_index("ablated")
        run.summary = (f"Zero-shot 6-way acc {a.loc['none'].acc6:.3f}; frustration recall {a.loc['none'].recall_frust:.3f}. After ablating frust direction: recall_frust {a.loc['frust'].recall_frust:.3f}, "
                       f"acc6 {a.loc['frust'].acc6:.3f}; frust-specific direction: recall_frust {a.loc['frust_specific'].recall_frust:.3f}; anger direction: recall_frust {a.loc['anger'].recall_frust:.3f}, "
                       f"recall_anger {a.loc['anger'].recall_anger:.3f}; random (mean of 3): recall_frust {a.loc[['random0','random1','random2']].recall_frust.mean():.3f}")
        run.outputs = [f"frustration/results/{C.slug(args.model)}/e4c_ablation.csv", f"frustration/results/{C.slug(args.model)}/e4c_summary.json"]
        print(run.summary)
