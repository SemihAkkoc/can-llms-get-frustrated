"""Headline numbers with domain-cluster bootstrap CIs and paired differences vs the TF-IDF baseline."""
import argparse, warnings
import numpy as np, pandas as pd
import common as C, probing as P, tracker
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--layers", type=int, nargs="+", default=[8, 14, 20, 24])
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)
df, X = P.load(args.model)
fold = P.domain_folds(df)
emo, typ, var, st, dom = df.emotion.values, df.type.values, df.variant.values, df.set.values, df.domain.values
y = (emo == "frust").astype(int)
v1, v2 = st == "v1", st == "v2"
v1neg = v1 & np.isin(emo, C.NEG)
core = v1 | v2
SETTINGS = {"v2_cv (in-distribution, hard set)": (v2, v2), "v1_to_v2 (templated -> hard)": (v1, v2), "v2_to_v1 (hard -> templated)": (v2, v1neg)}
m_v2 = lambda d, s: P.v2_metrics(d, s)["auc_v2_impl"]
m_v1 = lambda d, s: P.auc((d.emotion == "frust").values.astype(int), s, np.ones(len(d), bool))
m_rs = lambda d, s: P.v2_metrics(d, s)["auc_vs_R_success"]
m_pair = lambda d, s: P.pair_acc(d, s, "F_rep", "R_success")[0]


def boot(dsub, s_a, s_b, fn, n=1000, seed=0):
    """point estimates, CIs and CI of the paired difference a-b under a domain-cluster bootstrap."""
    rng = np.random.default_rng(seed)
    doms = dsub.domain.unique()
    idx_by = {g: np.where(dsub.domain.values == g)[0] for g in doms}
    A, B = [], []
    for _ in range(n):
        pick = rng.choice(doms, len(doms), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        dd = dsub.iloc[idx].copy().reset_index(drop=True)
        dd["domain"] = np.concatenate([[f"{g}#{j}"] * len(idx_by[g]) for j, g in enumerate(pick)])
        A.append(fn(dd, s_a[idx])); B.append(fn(dd, s_b[idx]))
    A, B = np.array(A), np.array(B)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"probe": float(fn(dsub, s_a)), "probe_ci": q(A), "tfidf": float(fn(dsub, s_b)), "tfidf_ci": q(B),
            "diff": float(fn(dsub, s_a) - fn(dsub, s_b)), "diff_ci": q(A - B), "p_boot_diff_le_0": float(np.mean(A - B <= 0))}


rows = []
tf_scores = {name: P.oof(df.text.values, y, fold, tr, te, P.tfidf_model) for name, (tr, te) in SETTINGS.items()}
for name, (tr, te) in SETTINGS.items():
    metrics = {"AUC implicit frust vs hard negatives": m_v2, "AUC vs R_success": m_rs, "pair acc F_rep>R_success": m_pair} if te is v2 else {"AUC frust vs other negatives (v1)": m_v1}
    for r in P.READOUTS:
        for l in args.layers:
            s = P.oof(X[r][:, l], y, fold, tr, te, P.act_model)
            ok = ~np.isnan(s)
            if te is v2:
                ok &= typ != "F_exp"
            dsub = df[ok].reset_index(drop=True)
            for mname, fn in metrics.items():
                b = boot(dsub, s[ok], tf_scores[name][ok], fn)
                rows.append(dict(setting=name, metric=mname, readout=r, layer=l, **b))
# E2: single frustration-specific direction (mean difference frust - other negatives), fit on train domains
for r in P.READOUTS:
    for l in args.layers:
        Xl = X[r][:, l]
        s = np.full(len(df), np.nan)
        for k in range(5):
            trk, tek = core & (fold != k), v2 & (fold == k)
            mu = {c: Xl[trk & (emo == c)].mean(0) for c in C.NEG}
            d = mu["frust"] - np.mean([mu[c] for c in ["anger", "annoy", "sad"]], 0)
            s[tek] = Xl[tek] @ C.unit(d)
        ok = ~np.isnan(s) & (typ != "F_exp")
        dsub = df[ok].reset_index(drop=True)
        tfs = P.oof(df.text.values, y, fold, core, v2, P.tfidf_model)
        for mname, fn in {"AUC implicit frust vs hard negatives": m_v2, "pair acc F_rep>R_success": m_pair}.items():
            rows.append(dict(setting="E2 1-D direction d_fs (fit on v1+v2 train domains) -> v2 held-out", metric=mname, readout=r, layer=l, **boot(dsub, s[ok], tfs[ok], fn)))
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "headline_stats.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
tab["probe_ci"] = tab.probe_ci.apply(lambda v: f"[{v[0]:.2f}, {v[1]:.2f}]"); tab["tfidf_ci"] = tab.tfidf_ci.apply(lambda v: f"[{v[0]:.2f}, {v[1]:.2f}]"); tab["diff_ci"] = tab.diff_ci.apply(lambda v: f"[{v[0]:+.2f}, {v[1]:+.2f}]")
print(tab.round(3).to_string(index=False))
