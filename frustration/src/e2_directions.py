"""R07 (E2): is the frustration direction distinct from anger / annoyance / sadness and from general negative valence?
Directions are class-mean differences relative to neutral (CAA-style), from v1+v2:
  d_c       = mean(c) - mean(neutral)                       c in frust, anger, annoy, sad, joy
  d_neg     = mean(anger, annoy, sad) - mean(neutral)       general negative affect WITHOUT frustration
  d_fs      = mean(frust) - mean(anger, annoy, sad)         frustration-specific mean difference
  d_fs_res  = d_frust with its projection on span{d_anger, d_annoy, d_sad} removed
Tests: cosine geometry with split-half reliability as noise ceiling, variance of d_frust explained by the other
negative emotions, and cross-validated 1-D projection AUCs (direction fit on train domains, scored on held-out domains)."""
import argparse, warnings
import numpy as np, pandas as pd
from joblib import delayed
from cpu_runtime import parallel
import common as C, probing as P, tracker

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--fixed_layer", type=int, default=14)
ap.add_argument("--n_split", type=int, default=50)
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)

df, X = P.load(args.model)
fold = P.domain_folds(df)
core = df.set.isin(["v1", "v2"]).values
emo, dom, typ = df.emotion.values, df.domain.values, df.type.values
NL = X["chat_last"].shape[1]
EM5 = ["frust", "anger", "annoy", "sad", "joy"]
OTHER = ["anger", "annoy", "sad"]
y = (emo == "frust").astype(int)
v1neg = (df.set == "v1").values & np.isin(emo, C.NEG)
v2_impl = (df.set == "v2").values & (typ != "F_exp")


def directions(Xl, mask):
    mu = {c: Xl[mask & (emo == c)].mean(0) for c in P.CLASSES6}
    d = {c: mu[c] - mu["neutral"] for c in EM5}
    other = np.mean([mu[c] for c in OTHER], 0)
    d["neg"] = other - mu["neutral"]
    d["valence"] = other - mu["joy"]
    d["fs"] = mu["frust"] - other
    B = np.stack([d[c] for c in OTHER], 1)                       # [dim, 3]
    coef, *_ = np.linalg.lstsq(B, d["frust"], rcond=None)
    d["fs_res"] = d["frust"] - B @ coef
    return d, mu


def layer_job(readout, l):
    Xl = X[readout][:, l]
    if np.allclose(Xl.std(0).max(), 0):
        return None
    d, mu = directions(Xl, core)
    res = {"readout": readout, "layer": l}
    for a in EM5 + ["neg", "valence"]:
        res[f"cos_frust_{a}"] = C.cos(d["frust"], d[a])
    for i, a in enumerate(OTHER):
        for b in OTHER[i + 1:]:
            res[f"cos_{a}_{b}"] = C.cos(d[a], d[b])
        res[f"cos_{a}_joy"] = C.cos(d[a], d["joy"])
    # variance of each negative-emotion direction explained by the other three
    for c in C.NEG:
        others = [o for o in C.NEG if o != c]
        B = np.stack([d[o] for o in others], 1)
        coef, *_ = np.linalg.lstsq(B, d[c], rcond=None)
        res[f"r2_{c}_from_others"] = 1 - np.sum((d[c] - B @ coef) ** 2) / np.sum(d[c] ** 2)
    res["norm_frust"] = np.linalg.norm(d["frust"])
    res["norm_fs_res"] = np.linalg.norm(d["fs_res"])
    res["mean_resid_norm"] = float(np.linalg.norm(Xl[core], axis=1).mean())

    # split-half reliability over domains (noise ceiling for the cosines)
    rng = np.random.default_rng(l)
    doms = np.array(sorted(set(dom[core])))
    rel = {c: [] for c in C.NEG}
    cross = {c: [] for c in OTHER}
    for _ in range(args.n_split):
        perm = rng.permutation(doms)
        A, B_ = np.isin(dom, perm[: len(perm) // 2]) & core, np.isin(dom, perm[len(perm) // 2:]) & core
        dA, _ = directions(Xl, A)
        dB, _ = directions(Xl, B_)
        for c in C.NEG:
            rel[c].append(C.cos(dA[c], dB[c]))
        for c in OTHER:
            cross[c].append(0.5 * (C.cos(dA["frust"], dB[c]) + C.cos(dB["frust"], dA[c])))
    for c in C.NEG:
        res[f"splithalf_{c}"] = float(np.mean(rel[c]))
    for c in OTHER:
        res[f"crosshalf_frust_{c}"] = float(np.mean(cross[c]))
        res[f"disatt_frust_{c}"] = float(np.mean(cross[c]) / np.sqrt(np.mean(rel["frust"]) * np.mean(rel[c])))

    # cross-validated 1-D projection AUCs: fit direction on train domains, score held-out domains
    proj = {k: np.full(len(df), np.nan) for k in ["frust", "neg", "fs", "fs_res", "random"]}
    rngd = np.random.default_rng(100 + l)
    for k in range(5):
        tr, te = core & (fold != k), core & (fold == k)
        dk, _ = directions(Xl, tr)
        dk["random"] = rngd.standard_normal(Xl.shape[1])
        for name in proj:
            proj[name][te] = Xl[te] @ C.unit(dk[name])
    for name, s in proj.items():
        res[f"proj_{name}/v1_otherneg"] = P.auc(y, s, v1neg)
        m = P.v2_metrics(df, np.where(v2_impl | (typ == "F_exp"), s, np.nan))
        res[f"proj_{name}/v2_impl"] = m["auc_v2_impl"]
        res[f"proj_{name}/v2_pair_rep"] = m["pair_rep"]
        res[f"proj_{name}/v2_pair_single"] = m["pair_single"]
    # full probe after removing the non-frustration negative subspace span{d_anger, d_annoy, d_sad, d_joy} (fit per fold)
    s = np.full(len(df), np.nan)
    for k in range(5):
        tr, te = core & (fold != k), core & (fold == k)
        dk, _ = directions(Xl, tr)
        Q, _ = np.linalg.qr(np.stack([dk[c] for c in OTHER + ["joy"]], 1))
        Xp = Xl - (Xl @ Q) @ Q.T
        m = P.act_model().fit(Xp[tr], y[tr])
        s[te] = m.decision_function(Xp[te])
    res["probe_after_removing_other_emotions/v1_otherneg"] = P.auc(y, s, v1neg)
    res["probe_after_removing_other_emotions/v2_impl"] = P.v2_metrics(df, np.where(v2_impl | (typ == "F_exp"), s, np.nan))["auc_v2_impl"]
    return res, {k: v.astype(np.float32) for k, v in d.items()}, {k: v.astype(np.float32) for k, v in mu.items()}


with tracker.Run("R07", {"model": args.model, "directions": "class-mean differences vs neutral, v1+v2", "readouts": P.READOUTS, "split_half": args.n_split,
                         "cv": "5-fold grouped by domain for projection AUCs", "fixed_layer": args.fixed_layer}) as run:
    jobs = [j for j in parallel()(delayed(layer_job)(r, l) for r in P.READOUTS for l in range(1, NL)) if j]
    tab = pd.DataFrame([j[0] for j in jobs])
    tab.to_csv(OUT / "e2_layer_table.csv", index=False)
    # save directions (fit on ALL v1+v2 data) for steering / ablation
    dirs = {}
    for res, d, mu in jobs:
        for k, v in d.items():
            dirs[f"{res['readout']}__{res['layer']}__{k}"] = v
        dirs[f"{res['readout']}__{res['layer']}__mu_all"] = np.mean(list(mu.values()), 0)
    np.savez(OUT / "directions.npz", **dirs)

    L = args.fixed_layer
    summ = {"fixed_layer": L}
    for r in P.READOUTS:
        t = tab[tab.readout == r].set_index("layer")
        summ[r] = t.loc[L].drop("readout").to_dict()
        # full 5x5 cosine matrix at the fixed layer
        d = {k: dirs[f"{r}__{L}__{k}"] for k in EM5 + ["neg", "valence", "fs", "fs_res"]}
        names = EM5 + ["neg", "fs", "fs_res"]
        summ[r]["cos_matrix"] = {"names": names, "values": [[C.cos(d[a], d[b]) for b in names] for a in names]}
    C.save_json(summ, OUT / "e2_summary.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
    r = "chat_last"
    t = tab[tab.readout == r].set_index("layer")
    ax = axes[0]
    M = np.array(summ[r]["cos_matrix"]["values"]); names = summ[r]["cos_matrix"]["names"]
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names))); ax.set_xticklabels(names, rotation=45); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"Cosine between emotion directions\n(each vs neutral), {r} layer {L}")
    ax = axes[1]
    for c, col in zip(OTHER, ["tab:red", "tab:orange", "tab:blue"]):
        ax.plot(t.index, t[f"cos_frust_{c}"], color=col, label=f"cos(frust, {c})")
        ax.plot(t.index, t[f"disatt_frust_{c}"], color=col, ls=":", lw=1)
    ax.plot(t.index, t.cos_frust_joy, color="tab:green", label="cos(frust, joy)")
    ax.plot(t.index, t.splithalf_frust, color="k", ls="--", label="split-half reliability of frust dir.")
    ax.set(title=f"Frustration direction vs other emotions ({r})\ndotted = reliability-corrected", xlabel="layer", ylabel="cosine", ylim=(-0.3, 1.05))
    ax.legend(fontsize=7.5)
    ax = axes[2]
    for c in C.NEG:
        ax.plot(t.index, t[f"r2_{c}_from_others"], label=f"{c}", lw=2.2 if c == "frust" else 1.2)
    ax.set(title="Share of each direction's variance explained\nby the other 3 negative emotions", xlabel="layer", ylabel="R²", ylim=(0, 1))
    ax.legend(fontsize=8)
    ax = axes[3]
    for name, lab in [("frust", "d_frust (frust − neutral)"), ("neg", "d_neg (other negatives − neutral)"), ("fs", "d_fs (frust − other negatives)"),
                      ("fs_res", "d_fs_res (orthogonal to anger/annoy/sad)"), ("random", "random direction")]:
        ax.plot(t.index, t[f"proj_{name}/v2_impl"], label=lab)
    ax.plot(t.index, t["probe_after_removing_other_emotions/v2_impl"], color="k", ls="--", label="full probe, other-emotion subspace removed")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set(title=f"Held-out 1-D projection AUC\non the v2 hard set ({r})", xlabel="layer", ylabel="AUC", ylim=(0.2, 1.01))
    ax.legend(fontsize=7.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(C.RES / "figures" / f"e2_directions_{C.slug(args.model)}.png", dpi=130)

    s = summ["chat_last"]
    run.summary = (f"chat_last L{L}: cos(frust, anger/annoy/sad) = {s['cos_frust_anger']:.2f}/{s['cos_frust_annoy']:.2f}/{s['cos_frust_sad']:.2f}, "
                   f"cos(frust, general-negative) {s['cos_frust_neg']:.2f}; split-half reliability of frust dir {s['splithalf_frust']:.2f}; "
                   f"{100*s['r2_frust_from_others']:.0f}% of frust-direction variance explained by other negatives. "
                   f"Held-out 1-D projection AUC on v2 hard: d_neg {s['proj_neg/v2_impl']:.2f}, d_frust {s['proj_frust/v2_impl']:.2f}, "
                   f"d_fs {s['proj_fs/v2_impl']:.2f}, d_fs_res {s['proj_fs_res/v2_impl']:.2f}, random {s['proj_random/v2_impl']:.2f}")
    run.outputs = [f"frustration/results/{C.slug(args.model)}/e2_layer_table.csv", f"frustration/results/{C.slug(args.model)}/e2_summary.json",
                   f"frustration/results/{C.slug(args.model)}/directions.npz", f"frustration/results/figures/e2_directions_{C.slug(args.model)}.png"]
    print(run.summary)
    pd.set_option("display.width", 260)
    cols = ["layer", "cos_frust_anger", "cos_frust_annoy", "cos_frust_sad", "cos_frust_joy", "cos_frust_neg", "splithalf_frust", "r2_frust_from_others",
            "proj_neg/v2_impl", "proj_frust/v2_impl", "proj_fs/v2_impl", "proj_fs_res/v2_impl", "proj_random/v2_impl", "proj_fs/v2_pair_rep", "proj_fs/v2_pair_single",
            "proj_fs/v1_otherneg", "probe_after_removing_other_emotions/v2_impl"]
    for r in ["chat_last", "text_mean"]:
        print(r)
        print(tab[tab.readout == r][cols].round(2).to_string(index=False))
