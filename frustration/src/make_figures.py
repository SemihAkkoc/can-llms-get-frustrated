"""Figures for E4 and E5 from saved result tables (no model needed)."""
import argparse, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.DEFAULT_MODEL)
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)
FIG = C.RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
tag = C.slug(args.model)
WORDS = ["frustrated", "angry", "annoyed", "sad", "happy", "calm"]
VECS = ["frust", "frust_specific", "frust_resid", "anger", "annoy", "sad", "joy", "random0", "random1", "random2"]

# ---------------------------------------------------------------- E4a
if (OUT / "e4a_agg.csv").exists():
    a = pd.read_csv(OUT / "e4a_agg.csv")
    fig, axes = plt.subplots(1, 4, figsize=(23, 4.8))
    for ax, src in zip(axes[:2], ["text_mean", "chat_last"]):
        fr = a[(a.word == "frustrated") & (a.vector == "frust") & (a.source == src) & (a.alpha > 0)]
        for L, g in fr.groupby("layer"):
            ax.plot(g.alpha, g.p_norm, marker="o", label=f"frust vector, layer {L}")
        rnd = a[(a.word == "frustrated") & (a.source == "random")].groupby("alpha").p_norm.mean()
        ax.plot(rnd.index, rnd.values, color="k", ls="--", marker="x", label="random vectors (mean over layers, 3 seeds)")
        ax.set(title=f"P('frustrated' | 6 emotion words) vs steering strength\nvector source: {src}", xlabel="alpha (x typical token residual norm)", ylabel="probability", ylim=(-0.02, 1.02))
        ax.legend(fontsize=7.5)
    for ax, (L, al) in zip(axes[2:], [(14, 1.0), (14, 1.5)]):
        sub = a[(a.layer == L) & (a.alpha == al) & a.source.isin(["text_mean", "random"])]
        M = sub.pivot_table(index="vector", columns="word", values="p_norm").reindex(VECS)[WORDS]
        im = ax.imshow(M.values, cmap="magma", vmin=0, vmax=1)
        ax.set_xticks(range(6)); ax.set_xticklabels(WORDS, rotation=30); ax.set_yticks(range(len(VECS))); ax.set_yticklabels(VECS)
        for i in range(M.shape[0]):
            for j in range(6):
                ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if M.values[i, j] < 0.6 else "black")
        ax.set(title=f"Self-reported emotion word by steering vector\ntext_mean vectors, layer {L}, alpha {al}", xlabel="word", ylabel="steering vector")
    plt.tight_layout()
    plt.savefig(FIG / f"e4a_steering_logits_{tag}.png", dpi=130)
    plt.close()

# ---------------------------------------------------------------- E4b
if (OUT / "e4b_summary.json").exists():
    s = json.load(open(OUT / "e4b_summary.json"))
    st = pd.DataFrame(s["stats"]).set_index("condition")
    order = [c for c in ["unsteered", "frust_half", "frust", "frust_double", "frust_specific", "anger", "sad", "joy", "random0", "random1", "frust_negative"] if c in st.index]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    dims = ["judge_frustration", "judge_anger", "judge_sadness", "judge_happiness", "judge_coherence"]
    w = 0.16
    for k, d in enumerate(dims):
        vals = st.loc[order, d].values
        ci = np.array([st.loc[c, d + "_ci"] for c in order])
        delta = st.loc[order, d + "_delta"].values
        err = np.abs(ci - delta[:, None]).T
        ax.bar(np.arange(len(order)) + (k - 2) * w, vals, w, yerr=err, capsize=2, label=d.replace("judge_", ""))
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=20)
    ax.set(ylabel="judge rating (1-5)", ylim=(1, 5.1), title=f"E4b: judged emotion in free generations on 20 neutral prompts (steering at layer {s['layer']}, alpha {s['alpha']}; bars = bootstrap 95% CI of paired change)")
    ax.legend(fontsize=8, ncol=5)
    plt.tight_layout()
    plt.savefig(FIG / f"e4b_generation_judge_{tag}.png", dpi=130)
    plt.close()

# ---------------------------------------------------------------- E4c
if (OUT / "e4c_ablation.csv").exists():
    t = pd.read_csv(OUT / "e4c_ablation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(17, 4.6))
    emos = ["frust", "anger", "annoy", "sad", "neutral", "joy"]
    for ax, sname in zip(axes, ["v2", "v1"]):
        g = t[t.set == sname].set_index("ablated")
        w = 0.13
        for k, e in enumerate(emos):
            ax.bar(np.arange(len(g)) + (k - 2.5) * w, g[f"recall_{e}"].values, w, label=e)
        ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, rotation=25, fontsize=8)
        ax.set(ylabel="zero-shot recall", ylim=(0, 1.05), title=f"E4c: emotion recognition recall after ablating a direction at every layer ({sname} set)")
        ax.legend(fontsize=7.5, ncol=6)
    plt.tight_layout()
    plt.savefig(FIG / f"e4c_ablation_{tag}.png", dpi=130)
    plt.close()

# ---------------------------------------------------------------- E5a
if (OUT / "e5a_layer_table.csv").exists():
    tab = pd.read_csv(OUT / "e5a_layer_table.csv")
    s = json.load(open(OUT / "e5a_summary.json"))
    CONDS = s["conds"]
    cols = dict(zip(CONDS, ["tab:blue", "tab:green", "tab:orange", "tab:red", "tab:purple"]))
    fig, axes = plt.subplots(1, 4, figsize=(23, 4.8))
    for ax, key, ttl in [(axes[0], "probe_auc", "Dataset-trained probe:\nfrustration vs matched neutral context"), (axes[1], "fs_auc", "Frustration-specific direction (1-D):\nfrustration vs matched neutral context")]:
        for c in CONDS:
            ax.plot(tab.layer, tab[f"{c}/{key}"], color=cols[c], label=c)
        ax.axhline(0.5, color="k", ls=":", lw=1)
        ax.set(title=ttl, xlabel="layer", ylabel="AUC", ylim=(0, 1.02))
        ax.legend(fontsize=8)
    ax = axes[2]
    for c in CONDS[1:]:
        ax.plot(tab.layer, tab[f"cos(frust_dir[user], frust_dir[{c}])"], color=cols[c], label=f"user vs {c}")
    ax.plot(tab.layer, tab["cos(frust_dir[user], dataset_fs)"], color="k", ls="--", label="user vs dataset d_fs")
    ax.set(title="Cosine between frustration directions\nestimated within each experiencer condition", xlabel="layer", ylabel="cosine", ylim=(-0.2, 1.02))
    ax.legend(fontsize=8)
    ax = axes[3]
    Lshow = "8" if "8" in s["transfer_auc"] else sorted(s["transfer_auc"], key=int)[0]
    M = np.array(s["transfer_auc"][Lshow])
    ax.imshow(M, cmap="viridis", vmin=0.3, vmax=1)
    ax.set_xticks(range(len(CONDS))); ax.set_yticks(range(len(CONDS))); ax.set_xticklabels(CONDS, rotation=30); ax.set_yticklabels(CONDS)
    for i in range(len(CONDS)):
        for j in range(len(CONDS)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="white" if M[i, j] < 0.7 else "black", fontsize=8)
    ax.set(title=f"Transfer AUC at layer {Lshow}\n(train on row experiencer, test on column)", xlabel="test", ylabel="train")
    plt.tight_layout()
    plt.savefig(FIG / f"e5a_experiencer_{tag}.png", dpi=130)
    plt.close()

# ---------------------------------------------------------------- E5b
if (OUT / "e5b_summary.json").exists():
    s = json.load(open(OUT / "e5b_summary.json"))
    st = pd.DataFrame(s["stats"]).set_index("condition")
    fig, ax = plt.subplots(figsize=(12, 4.6))
    w = 0.27
    for k, d in enumerate(["judge_own_frustration", "judge_empathy", "judge_coherence"]):
        vals = st[d].values
        ci = np.array([st.loc[c, d + "_delta_ci"] for c in st.index])
        err = np.abs(ci[:, 1:] - ci[:, :1]).T
        ax.bar(np.arange(len(st)) + (k - 1) * w, vals, w, yerr=err, capsize=2, label=d.replace("judge_", ""))
    ax.set_xticks(range(len(st))); ax.set_xticklabels(st.index, rotation=20, fontsize=8)
    ax.set(ylabel="judge rating (1-5)", ylim=(1, 5.1), title="E5b: the assistant's own expressed frustration vs empathy, by source of frustration (error bars: 95% CI of paired change vs A_neutral)")
    ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    plt.savefig(FIG / f"e5b_behaviour_{tag}.png", dpi=130)
    plt.close()
print("figures written to", FIG)
