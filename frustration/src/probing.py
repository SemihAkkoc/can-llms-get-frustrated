"""Shared probing utilities: data loading, grouped folds, probe/TF-IDF models, v2 hard-set metrics."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
import common as C

READOUTS = ["chat_last", "text_mean", "text_last"]
NEG_TYPES = ["R_success", "N_indiff", "N_routine", "A_rep", "S_rep", "Y_rep"]
CLASSES6 = ["frust", "anger", "annoy", "sad", "neutral", "joy"]


def load(model):
    df = pd.read_csv(C.DATA / "synthetic_contrastive.csv")
    acts = C.load_acts(model, "synthetic_contrastive")
    assert list(acts["ids"]) == list(df.id), "activation cache is stale: re-run cache_activations.py"
    X = {r: acts[r].astype(np.float32) for r in READOUTS}
    return df, X


def domain_folds(df, k=5, seed=0):
    """Fold index per row, grouped by topic domain (shared between v1 and v2); decoys get -1."""
    rng = np.random.default_rng(seed)
    doms = rng.permutation(sorted(set(df.domain) - {"decoy"}))
    fold_of = {d: i % k for i, d in enumerate(doms)}
    return np.array([fold_of.get(d, -1) for d in df.domain])


def act_model(C_=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_, max_iter=2000, class_weight="balanced"))


def tfidf_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True),
                         LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))


def oof(F, y, fold, train_mask, test_mask, make, multiclass=False):
    """Out-of-fold scores: for fold k fit on train_mask & fold!=k, score test_mask & fold==k. Train and test never share a domain."""
    s = np.full(len(y), np.nan) if not multiclass else np.full(len(y), -1)
    for k in sorted(set(fold[fold >= 0])):
        tr, te = train_mask & (fold != k) & (fold >= 0), test_mask & (fold == k)
        if te.sum() == 0:
            continue
        m = make().fit(F[tr], y[tr])
        s[te] = m.predict(F[te]) if multiclass else m.decision_function(F[te])
    return s


def auc(y, s, mask):
    return float(roc_auc_score(y[mask], s[mask]))


def pair_acc(df, s, a, b):
    """Fraction of domains where score(type a) > score(type b), for v2 rows."""
    sa = pd.Series(s[(df.type == a).values], index=df.domain[(df.type == a).values])
    sb = pd.Series(s[(df.type == b).values], index=df.domain[(df.type == b).values])
    d = (sa - sb.reindex(sa.index)).dropna()
    return float((d > 0).mean()), int(len(d))


def v2_metrics(df, s):
    """Metrics on the v2 hard set given frustration scores s (NaN outside the scored rows)."""
    t = df.type.values
    y = (df.emotion == "frust").values.astype(int)
    pos_impl = np.isin(t, ["F_rep", "F_single"])
    neg = np.isin(t, NEG_TYPES)
    out = {"auc_v2": auc(y, s, pos_impl | neg | (t == "F_exp")),
           "auc_v2_impl": auc(y, s, pos_impl | neg)}
    for nt in NEG_TYPES:
        out[f"auc_vs_{nt}"] = auc(y, s, pos_impl | (t == nt))
    out["pair_rep"] = pair_acc(df, s, "F_rep", "R_success")[0]
    out["pair_single"] = pair_acc(df, s, "F_single", "N_indiff")[0]
    return out


def boot_ci(df, s, fn, n_boot=1000, seed=0):
    """Cluster bootstrap over domains for any metric fn(df_subset, s_subset) -> float."""
    rng = np.random.default_rng(seed)
    ok = ~np.isnan(s)
    d = df[ok].reset_index(drop=True)
    sv = s[ok]
    doms = d.domain.unique()
    idx_by = {g: np.where(d.domain.values == g)[0] for g in doms}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(doms, len(doms), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        dd = d.iloc[idx].copy()
        dd["domain"] = np.concatenate([[f"{g}#{j}"] * len(idx_by[g]) for j, g in enumerate(pick)])
        try:
            vals.append(fn(dd.reset_index(drop=True), sv[idx]))
        except ValueError:
            pass
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
