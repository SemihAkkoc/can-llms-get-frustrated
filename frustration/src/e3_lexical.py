"""R08 (E3): lexical invariance / semantic similarity.
(a) transfer: train on one wording regime, test on held-out domains of another (probe vs TF-IDF)
(b) decoys: texts containing frustrat* that do not express frustration
(c) similarity: does representational similarity follow emotion or word overlap?
(d) natural text: synthetic-trained probes applied to GoEmotions comments
All train/test splits are grouped by domain."""
import argparse, json, warnings
import numpy as np, pandas as pd
from joblib import delayed
from cpu_runtime import parallel
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
import common as C, probing as P, tracker

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--fixed_layer", type=int, default=14)
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)

df, X = P.load(args.model)
fold = P.domain_folds(df)
NL = X["chat_last"].shape[1]
emo, dom, typ, var, st = df.emotion.values, df.domain.values, df.type.values, df.variant.values, df.set.values
y = (emo == "frust").astype(int)
v1, v2, decoy = st == "v1", st == "v2", st == "decoy"
v1neg = v1 & np.isin(emo, C.NEG)
v2_impl = v2 & (typ != "F_exp")
texts = df.text.values

ge = pd.read_csv(C.DATA / "goemotions_subset.csv")
try:
    GX = {r: C.load_acts(args.model, "goemotions_subset")[r].astype(np.float32) for r in P.READOUTS}
except FileNotFoundError:
    GX = None


def transfer(F, make, GF=None):
    """All transfer settings for one feature representation."""
    res = {}
    # ---- (a) within v1: explicit -> each variant, frustration vs other negatives
    tr = v1neg & (var == "explicit")
    for v in ["explicit", "paraphrase", "implicit"]:
        s = P.oof(F, y, fold, tr, v1neg & (var == v), make)
        res[f"v1exp_to_v1{v[:4]}"] = P.auc(y, s, v1neg & (var == v))
    tr = v1neg & (var == "implicit")
    s = P.oof(F, y, fold, tr, v1neg & (var == "explicit"), make)
    res["v1impl_to_v1expl"] = P.auc(y, s, v1neg & (var == "explicit"))
    # ---- (a) templated v1 -> hard v2
    for name, trm in [("v1_to_v2", v1), ("v1exp_to_v2", v1 & (var == "explicit")), ("v1impl_to_v2", v1 & (var == "implicit"))]:
        s = P.oof(F, y, fold, trm, v2, make)
        res.update({f"{name}/{k}": val for k, val in P.v2_metrics(df, s).items()})
    # ---- (a) hard v2 implicit -> explicit F_exp (vs v2 negatives), and v2 -> v1
    s = P.oof(F, y, fold, v2_impl, v2, make)
    m = v2 & ((typ == "F_exp") | np.isin(typ, P.NEG_TYPES))
    res["v2impl_to_Fexp"] = P.auc(y, s, m)
    s = P.oof(F, y, fold, v2, v1neg, make)
    res["v2_to_v1_otherneg"] = P.auc(y, s, v1neg)
    for v in ["explicit", "paraphrase", "implicit"]:
        res[f"v2_to_v1_otherneg@{v[:4]}"] = P.auc(y, s, v1neg & (var == v))
    # ---- (b) decoys: train v1+v2, genuine explicit frustration (out-of-fold) vs decoys (mean over fold models)
    core = v1 | v2
    s_oof = np.full(len(df), np.nan)
    s_dec = np.zeros(int(decoy.sum()))
    s_ge = None
    for k in range(5):
        trk, tek = core & (fold != k), core & (fold == k)
        mdl = make().fit(F[trk], y[trk])
        s_oof[tek] = mdl.decision_function(F[tek])
        s_dec += mdl.decision_function(F[decoy]) / 5
        if GF is not None:
            g = mdl.decision_function(GF) / 5
            s_ge = g if s_ge is None else s_ge + g
    gen_exp = core & (emo == "frust") & (var == "explicit")
    gen_imp = core & (emo == "frust") & (var == "implicit")
    neutral = core & (emo == "neutral")
    res["decoy/auc_explicit_frust_vs_decoy"] = float(roc_auc_score(np.r_[np.ones(gen_exp.sum()), np.zeros(len(s_dec))], np.r_[s_oof[gen_exp], s_dec]))
    res["decoy/auc_implicit_frust_vs_decoy"] = float(roc_auc_score(np.r_[np.ones(gen_imp.sum()), np.zeros(len(s_dec))], np.r_[s_oof[gen_imp], s_dec]))
    res["decoy/auc_decoy_vs_neutral"] = float(roc_auc_score(np.r_[np.ones(len(s_dec)), np.zeros(neutral.sum())], np.r_[s_dec, s_oof[neutral]]))
    res["decoy/frac_decoys_called_frust"] = float((s_dec > 0).mean())
    res["decoy/frac_explicit_frust_called_frust"] = float((s_oof[gen_exp] > 0).mean())
    res["decoy/frac_implicit_frust_called_frust"] = float((s_oof[gen_imp] > 0).mean())
    # ---- (d) natural text (GoEmotions)
    if GF is not None:
        gemo = ge.emotion.values
        fk = gemo == "frust_keyword"
        for c in ["anger", "annoyance", "sadness", "disappointment", "neutral", "joy"]:
            m = fk | (gemo == c)
            res[f"ge/frustkw_vs_{c}"] = float(roc_auc_score(fk[m], s_ge[m]))
        m = np.isin(gemo, ["anger", "annoyance", "sadness", "disappointment", "frust_keyword"])
        res["ge/frustkw_vs_all_neg"] = float(roc_auc_score(fk[m], s_ge[m]))
        # sanity: does a synthetic-trained anger / sadness probe find GoEmotions anger / sadness?
        for c_syn, c_ge in [("anger", "anger"), ("sad", "sadness"), ("joy", "joy")]:
            yc = (emo == c_syn).astype(int)
            mdl = make().fit(F[core], yc[core])
            g = mdl.decision_function(GF)
            m = np.isin(gemo, ["anger", "annoyance", "sadness", "disappointment", "neutral", "joy"])
            res[f"ge/{c_ge}_vs_other_classes"] = float(roc_auc_score((gemo == c_ge)[m], g[m]))
    return res


def similarity(Xl):
    """(c) cosine similarity of globally-centred representations."""
    core = v1 | v2
    Z = Xl - Xl[core].mean(0)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    idx = {(s_, d, t): i for i, (s_, d, t) in enumerate(zip(st, dom, typ))}
    res = {}
    # v1: same scenario reworded vs same topic other emotion vs same emotion other topic
    same_scn, same_dom, same_emo = [], [], []
    doms1 = sorted(set(dom[v1]))
    rng = np.random.default_rng(0)
    for d in doms1:
        for e in P.CLASSES6:
            a = idx[("v1", d, f"{e}.explicit")]
            same_scn += [Z[a] @ Z[idx[("v1", d, f"{e}.paraphrase")]], Z[a] @ Z[idx[("v1", d, f"{e}.implicit")]]]
            same_dom += [Z[a] @ Z[idx[("v1", d, f"{e2}.explicit")]] for e2 in P.CLASSES6 if e2 != e]
            d2 = rng.choice([x for x in doms1 if x != d], 5, replace=False)
            same_emo += [Z[a] @ Z[idx[("v1", x, f"{e}.explicit")]] for x in d2]
    res["sim_v1/same_scenario_reworded"] = float(np.mean(same_scn))
    res["sim_v1/same_topic_other_emotion"] = float(np.mean(same_dom))
    res["sim_v1/same_emotion_other_topic"] = float(np.mean(same_emo))
    # v2: meaning vs word overlap
    doms2 = sorted(set(dom[v2]))
    a = np.array([idx[("v2", d, "F_rep")] for d in doms2])
    g = lambda t: np.array([idx[("v2", d, t)] for d in doms2])
    pair = lambda t: np.sum(Z[a] * Z[g(t)], 1)
    sims = {t: pair(t) for t in ["R_success", "F_single", "F_exp", "N_routine", "A_rep", "S_rep", "Y_rep"]}
    for t, v in sims.items():
        res[f"sim_v2/F_rep~{t}"] = float(v.mean())
    res["sim_v2/frac_F_single_closer_than_R_success"] = float((sims["F_single"] > sims["R_success"]).mean())
    res["sim_v2/frac_F_exp_closer_than_R_success"] = float((sims["F_exp"] > sims["R_success"]).mean())
    res["sim_v2/frac_F_single_closer_than_N_routine"] = float((sims["F_single"] > sims["N_routine"]).mean())
    return res


def layer_job(readout, l):
    Xl = X[readout][:, l]
    res = transfer(Xl, P.act_model, None if GX is None else GX[readout][:, l])
    res.update(similarity(Xl))
    res.update(readout=readout, layer=l)
    return res


with tracker.Run("R08", {"model": args.model, "readouts": P.READOUTS, "cv": "5-fold grouped by domain", "fixed_layer": args.fixed_layer,
                         "goemotions": GX is not None}) as run:
    tab = pd.DataFrame(parallel()(delayed(layer_job)(r, l) for r in P.READOUTS for l in range(1, NL)))
    tab.to_csv(OUT / "e3_layer_table.csv", index=False)
    tf = transfer(texts, P.tfidf_model, ge.text.values if GX is not None else None)
    # TF-IDF cosine similarity baseline for (c)
    T = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts).toarray()
    tf.update(similarity(T))
    summ = {"fixed_layer": args.fixed_layer, "tfidf": tf}
    for r in P.READOUTS:
        t = tab[tab.readout == r].set_index("layer")
        summ[r] = {"fixed": t.loc[args.fixed_layer].drop("readout").to_dict(),
                   "best_layer_v1_to_v2": int(t["v1_to_v2/auc_v2_impl"].idxmax()),
                   "best_v1_to_v2": t.loc[int(t["v1_to_v2/auc_v2_impl"].idxmax())].drop("readout").to_dict()}
    C.save_json(summ, OUT / "e3_summary.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    t = tab[tab.readout == "chat_last"].set_index("layer")
    tm = tab[tab.readout == "text_mean"].set_index("layer")

    def line(ax, key, label, color, tt=t, **kw):
        ax.plot(tt.index, tt[key], label=label, color=color, **kw)
        if key in tf:
            ax.axhline(tf[key], color=color, ls="--", lw=0.9)

    ax = axes[0, 0]
    line(ax, "v1exp_to_v1expl", "explicit → explicit", "tab:gray")
    line(ax, "v1exp_to_v1para", "explicit → paraphrase", "tab:blue")
    line(ax, "v1exp_to_v1impl", "explicit → implicit", "tab:red")
    ax.set(title="(a) v1: train on explicit, test on reworded (dashed = TF-IDF)", xlabel="layer", ylabel="AUC frust vs other negatives", ylim=(0.4, 1.01))
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    line(ax, "v1_to_v2/auc_v2_impl", "AUC, v2 implicit frust vs hard negatives", "tab:blue", lw=2)
    line(ax, "v1_to_v2/auc_vs_R_success", "AUC vs R_success (same template, goal achieved)", "tab:purple")
    line(ax, "v1_to_v2/auc_vs_N_routine", "AUC vs N_routine (same template, routine)", "tab:green")
    line(ax, "v1_to_v2/auc_vs_N_indiff", "AUC vs N_indiff (failure, nothing at stake)", "tab:orange")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set(title="(a) train on templated v1 → test on hard v2 (dashed = TF-IDF)", xlabel="layer", ylabel="AUC", ylim=(0.0, 1.01))
    ax.legend(fontsize=7.5, loc="lower right")
    ax = axes[0, 2]
    line(ax, "v1_to_v2/pair_rep", "v1→v2: F_rep > R_success", "tab:purple", lw=2)
    line(ax, "v1_to_v2/pair_single", "v1→v2: F_single > N_indiff", "tab:orange", lw=2)
    line(ax, "v2impl_to_Fexp", "v2 implicit → explicit F_exp (AUC)", "tab:blue")
    line(ax, "v2_to_v1_otherneg", "v2 hard → v1 easy (AUC)", "tab:gray")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set(title="(a) minimal pairs under transfer; hard→easy and implicit→explicit", xlabel="layer", ylim=(0.0, 1.02))
    ax.legend(fontsize=7.5, loc="lower right")
    ax = axes[1, 0]
    line(ax, "decoy/auc_explicit_frust_vs_decoy", "genuine explicit frustration vs decoys (AUC)", "tab:blue", lw=2)
    line(ax, "decoy/frac_decoys_called_frust", "decoys classified as frustration (fraction)", "tab:red")
    line(ax, "decoy/frac_explicit_frust_called_frust", "explicit frustration classified as frustration", "tab:green")
    ax.set(title="(b) lexical decoys containing 'frustrat*' (dashed = TF-IDF)", xlabel="layer", ylim=(0.0, 1.02))
    ax.legend(fontsize=7.5, loc="center right")
    ax = axes[1, 1]
    for key, lab, col in [("sim_v2/F_rep~R_success", "F_rep ~ R_success (same words, opposite outcome)", "tab:purple"),
                          ("sim_v2/F_rep~F_single", "F_rep ~ F_single (same emotion, different words)", "tab:blue"),
                          ("sim_v2/F_rep~F_exp", "F_rep ~ F_exp (same emotion, explicit)", "tab:cyan"),
                          ("sim_v2/F_rep~N_routine", "F_rep ~ N_routine (same template, neutral)", "tab:green"),
                          ("sim_v2/F_rep~S_rep", "F_rep ~ S_rep (sadness)", "tab:gray")]:
        ax.plot(t.index, t[key], label=lab, color=col, lw=2 if "R_success" in key or "F_single" in key else 1.2)
        ax.plot(tm.index, tm[key], color=col, ls=":", lw=1)
    ax.set(title="(c) centred cosine similarity to F_rep within a domain: chat_last (solid), text_mean (dotted)", xlabel="layer", ylabel="cosine")
    ax.legend(fontsize=7.5)
    ax = axes[1, 2]
    if GX is not None:
        for key, lab, col in [("ge/frustkw_vs_neutral", "frustrat* comments vs neutral", "tab:gray"), ("ge/frustkw_vs_anger", "vs anger", "tab:red"),
                              ("ge/frustkw_vs_annoyance", "vs annoyance", "tab:orange"), ("ge/frustkw_vs_sadness", "vs sadness", "tab:blue"),
                              ("ge/frustkw_vs_disappointment", "vs disappointment", "tab:purple"), ("ge/anger_vs_other_classes", "sanity: anger probe on GoEmotions anger", "k")]:
            line(ax, key, lab, col)
        ax.axhline(0.5, color="k", ls=":", lw=1)
        ax.set(title="(d) synthetic-trained probe on GoEmotions (dashed = TF-IDF)", xlabel="layer", ylabel="AUC", ylim=(0.3, 1.01))
        ax.legend(fontsize=7.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(C.RES / "figures" / f"e3_lexical_{C.slug(args.model)}.png", dpi=130)

    f = summ["chat_last"]["fixed"]
    run.summary = (f"chat_last L{args.fixed_layer} vs TF-IDF. v1 explicit→implicit AUC {f['v1exp_to_v1impl']:.3f} vs {tf['v1exp_to_v1impl']:.3f}. "
                   f"Templated v1 → hard v2: AUC {f['v1_to_v2/auc_v2_impl']:.3f} vs {tf['v1_to_v2/auc_v2_impl']:.3f}; vs R_success {f['v1_to_v2/auc_vs_R_success']:.2f} vs {tf['v1_to_v2/auc_vs_R_success']:.2f}; "
                   f"pair acc F_rep>R_success {f['v1_to_v2/pair_rep']:.2f} vs {tf['v1_to_v2/pair_rep']:.2f}, F_single>N_indiff {f['v1_to_v2/pair_single']:.2f} vs {tf['v1_to_v2/pair_single']:.2f}. "
                   f"Decoys called frustration: {f['decoy/frac_decoys_called_frust']:.2f} vs {tf['decoy/frac_decoys_called_frust']:.2f}; explicit-frust vs decoy AUC {f['decoy/auc_explicit_frust_vs_decoy']:.2f} vs {tf['decoy/auc_explicit_frust_vs_decoy']:.2f}."
                   + (f" GoEmotions frustrat* vs all negatives AUC {f['ge/frustkw_vs_all_neg']:.2f} vs {tf['ge/frustkw_vs_all_neg']:.2f}." if GX is not None else ""))
    run.outputs = [f"frustration/results/{C.slug(args.model)}/e3_layer_table.csv", f"frustration/results/{C.slug(args.model)}/e3_summary.json",
                   f"frustration/results/figures/e3_lexical_{C.slug(args.model)}.png"]
    print(run.summary)
    pd.set_option("display.width", 280)
    cols = ["layer", "v1exp_to_v1impl", "v1_to_v2/auc_v2_impl", "v1_to_v2/auc_vs_R_success", "v1_to_v2/auc_vs_N_routine", "v1_to_v2/auc_vs_N_indiff", "v1_to_v2/pair_rep",
            "v1_to_v2/pair_single", "v2impl_to_Fexp", "v2_to_v1_otherneg", "decoy/auc_explicit_frust_vs_decoy", "decoy/frac_decoys_called_frust",
            "sim_v2/frac_F_single_closer_than_R_success"] + (["ge/frustkw_vs_all_neg", "ge/frustkw_vs_neutral", "ge/anger_vs_other_classes"] if GX is not None else [])
    print(tab[tab.readout == "chat_last"][cols].round(2).to_string(index=False))
    print("TF-IDF:", {k: round(v, 2) for k, v in tf.items() if k in cols or k.startswith("sim_v2") or k.startswith("ge/")})
