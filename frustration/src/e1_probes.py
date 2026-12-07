"""R05 (baselines) + R06 (E1 per-layer linear probes).
All evaluation is 5-fold cross-validation grouped by topic domain: no domain is ever in both train and test.
Settings (label = frustration vs not):
  v1_otherneg : train+test on v1 (templated/easy), frustration vs anger/annoyance/sadness
  v2_cv       : train+test on v2 hard set (minimal pairs + hard negatives)
  all_to_v2   : train on v1+v2, test on v2 hard set
plus 6-way emotion classification trained on v1+v2."""
import argparse, json, warnings
import numpy as np, pandas as pd
from joblib import delayed
from cpu_runtime import parallel
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import common as C, probing as P, tracker

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--C", type=float, default=0.1)
ap.add_argument("--n_perm", type=int, default=10)
ap.add_argument("--fixed_layer", type=int, default=14, help="pre-specified mid layer reported next to the best layer")
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)
OUT.mkdir(parents=True, exist_ok=True)

df, X = P.load(args.model)
fold = P.domain_folds(df)
NL = X["chat_last"].shape[1]
y = (df.emotion == "frust").values.astype(int)
y6 = np.array([P.CLASSES6.index(e) if e in P.CLASSES6 else -1 for e in df.emotion])
v1, v2 = (df.set == "v1").values, (df.set == "v2").values
v1neg = v1 & df.emotion.isin(C.NEG).values
texts = df.text.values
make_act = lambda: P.act_model(args.C)


def evaluate(F, make):
    """All E1 settings for one feature representation. Returns (metrics dict, oof-score dict)."""
    res, keep = {}, {}
    s = P.oof(F, y, fold, v1neg, v1neg, make)
    res["v1_otherneg"] = P.auc(y, s, v1neg)
    s = P.oof(F, y, fold, v2, v2, make)
    res.update({f"v2_cv/{k}": v for k, v in P.v2_metrics(df, s).items()})
    keep["v2_cv"] = s
    s = P.oof(F, y, fold, v1 | v2, v2, make)
    res.update({f"all_to_v2/{k}": v for k, v in P.v2_metrics(df, s).items()})
    keep["all_to_v2"] = s
    pred = P.oof(F, y6, fold, v1 | v2, v1 | v2, make, multiclass=True)
    res["acc6_v1"] = accuracy_score(y6[v1], pred[v1])
    res["acc6_v2"] = accuracy_score(y6[v2], pred[v2])
    keep["pred6"] = pred
    return res, keep


def layer_job(readout, l):
    res, keep = evaluate(X[readout][:, l], make_act)
    res.update(readout=readout, layer=l)
    return res, keep


def perm_job(l, seed):
    """Shuffled-label control on the v2 hard set: permute labels within each domain (keeps 3 positives per domain)."""
    r = np.random.default_rng(1000 + seed)
    yp = y.copy()
    for d in df.domain[v2].unique():
        idx = np.where(v2 & (df.domain.values == d))[0]
        yp[idx] = r.permutation(y[idx])
    s = P.oof(X["chat_last"][:, l], yp, fold, v2, v2, make_act)
    return P.auc(yp, s, v2)


CI_METRICS = {
    "auc_v2_impl": lambda d, s: P.v2_metrics(d, s)["auc_v2_impl"],
    "auc_vs_R_success": lambda d, s: P.v2_metrics(d, s)["auc_vs_R_success"],
    "auc_vs_N_indiff": lambda d, s: P.v2_metrics(d, s)["auc_vs_N_indiff"],
    "pair_rep": lambda d, s: P.pair_acc(d, s, "F_rep", "R_success")[0],
    "pair_single": lambda d, s: P.pair_acc(d, s, "F_single", "N_indiff")[0],
}


def with_ci(s):
    return {k: [fn(df[~np.isnan(s)].reset_index(drop=True), s[~np.isnan(s)]), *P.boot_ci(df, s, fn)] for k, fn in CI_METRICS.items()}


# ------------------------------------------------------------------ R05 baselines
with tracker.Run("R05", {"model": args.model, "cv": "5-fold grouped by domain", "baselines": f"TF-IDF(1-2gram)+LR, length-only LR, shuffled labels (n_perm={args.n_perm}/layer, within-domain)"}) as run:
    base = {}
    tf_res, tf_keep = evaluate(texts, P.tfidf_model)
    base["tfidf"] = tf_res
    base["tfidf_ci"] = {st: with_ci(tf_keep[st]) for st in ("v2_cv", "all_to_v2")}
    Lfeat = np.c_[df.n_words.values, df.text.str.len().values].astype(float)
    len_res, _ = evaluate(Lfeat, lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")))
    base["length"] = len_res
    perm_layers = sorted(set(list(range(0, NL, 4)) + [NL - 1]))
    null = np.array(parallel()(delayed(perm_job)(l, sd) for l in perm_layers for sd in range(args.n_perm)))
    base["shuffled_v2_cv_auc"] = {"mean": null.mean(), "p95": np.percentile(null, 95), "max": null.max(), "n": len(null)}
    C.save_json(base, OUT / "baselines.json")
    np.savez(OUT / "baseline_oof.npz", **{f"tfidf__{k}": v for k, v in tf_keep.items()})
    run.summary = (f"TF-IDF: v1 frust-vs-other-neg AUC {tf_res['v1_otherneg']:.3f}; v2 hard set (CV) implicit AUC {tf_res['v2_cv/auc_v2_impl']:.3f}, "
                   f"minimal-pair acc F_rep>R_success {tf_res['v2_cv/pair_rep']:.2f}, F_single>N_indiff {tf_res['v2_cv/pair_single']:.2f}; "
                   f"6-way acc v1 {tf_res['acc6_v1']:.3f} / v2 {tf_res['acc6_v2']:.3f}. Length-only: v1 {len_res['v1_otherneg']:.3f}, v2 {len_res['v2_cv/auc_v2_impl']:.3f}. "
                   f"Shuffled-label probe on v2: mean {null.mean():.3f}, 95th pct {np.percentile(null, 95):.3f}")
    run.outputs = [f"frustration/results/{C.slug(args.model)}/baselines.json"]
    print(run.summary)

# ------------------------------------------------------------------ R06 E1
with tracker.Run("R06", {"model": args.model, "probe": f"StandardScaler + L2 logistic regression (C={args.C}, balanced)", "cv": "5-fold grouped by domain",
                         "readouts": P.READOUTS, "layers": f"0..{NL-1}", "n_v1": int(v1.sum()), "n_v2": int(v2.sum()),
                         "ci": "cluster bootstrap over domains (1000)", "fixed_layer": args.fixed_layer}) as run:
    jobs = parallel()(delayed(layer_job)(r, l) for r in P.READOUTS for l in range(NL))
    tab = pd.DataFrame([j[0] for j in jobs])
    keep = {(j[0]["readout"], j[0]["layer"]): j[1] for j in jobs}
    tab.to_csv(OUT / "e1_layer_table.csv", index=False)
    np.savez(OUT / "e1_oof.npz", **{f"{r}__{l}__{k}": v for (r, l), d in keep.items() for k, v in d.items()})

    summary = {"n_v1": int(v1.sum()), "n_v2": int(v2.sum()), "fixed_layer": args.fixed_layer}
    for r in P.READOUTS:
        t = tab[tab.readout == r].set_index("layer")
        best = int(t["v2_cv/auc_v2_impl"].idxmax())
        summary[r] = {"best_layer_by_v2_cv": best}
        for tag, l in (("best", best), ("fixed", args.fixed_layer)):
            cm = confusion_matrix(y6[v2], keep[(r, l)]["pred6"][v2], labels=range(6))
            summary[r][tag] = {"layer": l, "row": t.loc[l].drop("readout").to_dict(),
                               "ci": {st: with_ci(keep[(r, l)][st]) for st in ("v2_cv", "all_to_v2")},
                               "confusion6_v2": cm, "classes": P.CLASSES6}
    C.save_json(summary, OUT / "e1_summary.json")

    # ---------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = json.load(open(OUT / "baselines.json"))
    tf = base["tfidf"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    t = tab[tab.readout == "chat_last"].set_index("layer")

    ax = axes[0, 0]
    ax.plot(t.index, t.v1_otherneg, label="v1 easy set: frustration vs other negatives", color="tab:gray")
    ax.plot(t.index, t["v2_cv/auc_v2_impl"], label="v2 hard set (implicit items), CV", color="tab:blue", lw=2)
    ax.plot(t.index, t["all_to_v2/auc_v2_impl"], label="train v1+v2 → test v2 hard", color="tab:green", lw=2)
    ax.axhline(tf["v2_cv/auc_v2_impl"], color="tab:blue", ls="--", lw=1, label="TF-IDF on v2 hard (CV)")
    ax.axhline(tf["v1_otherneg"], color="tab:gray", ls="--", lw=1, label="TF-IDF on v1 easy")
    ax.axhline(base["shuffled_v2_cv_auc"]["p95"], color="k", ls=":", lw=1, label="shuffled labels 95th pct")
    ax.set(title="E1: frustration probe AUC by layer\n(chat_last readout, grouped CV)", xlabel="layer", ylabel="AUC", ylim=(0.4, 1.01))
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[0, 1]
    for r in P.READOUTS:
        tt = tab[tab.readout == r].set_index("layer")
        ax.plot(tt.index, tt["v2_cv/auc_v2_impl"], label=r)
    ax.axhline(tf["v2_cv/auc_v2_impl"], color="tab:red", ls="--", lw=1, label="TF-IDF")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set(title="v2 hard set (CV) by readout", xlabel="layer", ylabel="AUC", ylim=(0.4, 1.01))
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    for nt in P.NEG_TYPES:
        ax.plot(t.index, t[f"v2_cv/auc_vs_{nt}"], label=f"vs {nt}")
        ax.axhline(tf[f"v2_cv/auc_vs_{nt}"], ls="--", lw=0.7, color=ax.lines[-1].get_color())
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set(title="v2 hard set: implicit frustration vs each\nhard-negative type (dashed = TF-IDF)", xlabel="layer", ylabel="AUC", ylim=(0.2, 1.01))
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1, 0]
    ax.plot(t.index, t["v2_cv/pair_rep"], label="F_rep > R_success (same setup, blocked vs achieved)", color="tab:purple", lw=2)
    ax.plot(t.index, t["v2_cv/pair_single"], label="F_single > N_indiff (same failure, stake vs none)", color="tab:orange", lw=2)
    ax.axhline(tf["v2_cv/pair_rep"], color="tab:purple", ls="--", lw=1)
    ax.axhline(tf["v2_cv/pair_single"], color="tab:orange", ls="--", lw=1)
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set(title="Minimal-pair accuracy on v2 (dashed = TF-IDF)", xlabel="layer", ylabel="fraction of domains ranked correctly", ylim=(0.2, 1.02))
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1, 1]
    for r in P.READOUTS:
        tt = tab[tab.readout == r].set_index("layer")
        ax.plot(tt.index, tt.acc6_v2, label=f"{r} (v2 hard)")
    ax.plot(t.index, t.acc6_v1, label="chat_last (v1 easy)", color="tab:gray", ls="-.")
    ax.axhline(tf["acc6_v2"], color="tab:red", ls="--", lw=1, label="TF-IDF (v2 hard)")
    ax.axhline(1 / 6, color="k", ls=":", lw=1)
    ax.set(title="6-way emotion classification accuracy", xlabel="layer", ylabel="accuracy", ylim=(0, 1.02))
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    cm = np.array(summary["chat_last"]["best"]["confusion6_v2"])
    im = ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.set_xticklabels(P.CLASSES6, rotation=45); ax.set_yticklabels(P.CLASSES6)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] / max(cm[i].sum(), 1) > 0.5 else "black")
    ax.set(title=f"6-way confusion on v2 hard, chat_last L{summary['chat_last']['best']['layer']} (rows = true)", xlabel="predicted")
    plt.tight_layout()
    (C.RES / "figures").mkdir(exist_ok=True)
    plt.savefig(C.RES / "figures" / f"e1_layer_curves_{C.slug(args.model)}.png", dpi=130)

    b, f = summary["chat_last"]["best"], summary["chat_last"]["fixed"]
    ci = b["ci"]["v2_cv"]
    run.summary = (f"chat_last on v2 hard set (CV): best L{b['layer']} implicit AUC {ci['auc_v2_impl'][0]:.3f} [{ci['auc_v2_impl'][1]:.3f}, {ci['auc_v2_impl'][2]:.3f}], "
                   f"pair acc F_rep>R_success {ci['pair_rep'][0]:.2f}, F_single>N_indiff {ci['pair_single'][0]:.2f}; "
                   f"pre-specified L{f['layer']}: AUC {f['row']['v2_cv/auc_v2_impl']:.3f}, pairs {f['row']['v2_cv/pair_rep']:.2f}/{f['row']['v2_cv/pair_single']:.2f}. "
                   f"TF-IDF: AUC {tf['v2_cv/auc_v2_impl']:.3f}, pairs {tf['v2_cv/pair_rep']:.2f}/{tf['v2_cv/pair_single']:.2f}. "
                   f"6-way acc on v2 at L{f['layer']}: {f['row']['acc6_v2']:.3f} (TF-IDF {tf['acc6_v2']:.3f}, chance 0.167).")
    run.outputs = [f"frustration/results/{C.slug(args.model)}/e1_layer_table.csv", f"frustration/results/{C.slug(args.model)}/e1_summary.json",
                   f"frustration/results/figures/e1_layer_curves_{C.slug(args.model)}.png"]
    print(run.summary)
    cols = ["layer", "v1_otherneg", "v2_cv/auc_v2_impl", "v2_cv/auc_vs_R_success", "v2_cv/auc_vs_N_indiff", "v2_cv/auc_vs_N_routine", "v2_cv/auc_vs_A_rep",
            "v2_cv/auc_vs_S_rep", "v2_cv/auc_vs_Y_rep", "v2_cv/pair_rep", "v2_cv/pair_single", "all_to_v2/auc_v2_impl", "acc6_v1", "acc6_v2"]
    pd.set_option("display.width", 250)
    print(tab[tab.readout == "chat_last"][cols].round(3).to_string(index=False))
    print("TF-IDF:", {k: round(v, 3) for k, v in tf.items()})
