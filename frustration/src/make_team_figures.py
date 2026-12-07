"""Figures for the team-dataset runs (T03-T10) from saved tables."""
import argparse, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C
import teamcfg as TC
TP = TC.P

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.DEFAULT_MODEL)
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)
FIG = C.RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
tag = C.slug(args.model)
WORDS = ["frustrated", "angry", "annoyed", "sad", "happy", "calm"]

# ---------------------------------------------------------------- E1 / E3 / cross-dataset
tab = pd.read_csv(OUT / f"{TP}e1_e3_layer_table.csv")
tf = json.load(open(OUT / f"{TP}baselines.json"))["tfidf"]
fig, axes = plt.subplots(1, 3, figsize=(20, 5))
ax = axes[0]
for r, ls in [("chat_last", "-"), ("text_mean", "--")]:
    t = tab[tab.readout == r].set_index("layer")
    ax.plot(t.index, t["E1_domcv/auc@impl"], ls=ls, color="tab:blue", label=f"E1 all tiers -> implicit ({r})")
    ax.plot(t.index, t["E3_domcv/expl->impl"], ls=ls, color="tab:orange", label=f"E3 explicit -> implicit ({r})")
    ax.plot(t.index, t["E3_domcv/expl->para"], ls=ls, color="tab:green", label=f"E3 explicit -> paraphrased ({r})")
ax.axhline(tf["E1_domcv/auc@impl"], color="tab:blue", ls=":", lw=1)
ax.axhline(tf["E3_domcv/expl->impl"], color="tab:orange", ls=":", lw=1)
ax.axhline(tf["E3_domcv/expl->para"], color="tab:green", ls=":", lw=1, label="dotted = TF-IDF")
ax.set(title="Team data, domain-held-out CV:\nfrustrated vs nominal", xlabel="layer", ylabel="AUC", ylim=(0.5, 1.01))
ax.legend(fontsize=7)
ax = axes[1]
t = tab[tab.readout == "chat_last"].set_index("layer")
for k, lab, col in [("team->claude/v1_frust_vs_neutral", "frustration vs neutral", "tab:gray"), ("team->claude/v1_frust_vs_sad", "frustration vs sadness", "tab:blue"),
                    ("team->claude/v1_frust_vs_annoy", "frustration vs annoyance", "tab:orange"), ("team->claude/v1_frust_vs_anger", "frustration vs anger", "tab:red"),
                    ("team->claude/v2_auc_v2_impl", "v2 hard set (implicit)", "tab:purple")]:
    ax.plot(t.index, t[k], color=col, label=lab)
    if k in tf:
        ax.axhline(tf[k], color=col, ls=":", lw=1)
ax.axhline(0.5, color="k", ls=":", lw=0.8)
ax.set(title="Probe trained on TEAM data, tested on the\nClaude-written set (chat_last; dotted = TF-IDF)", xlabel="layer", ylabel="AUC", ylim=(0, 1.01))
ax.legend(fontsize=8)
ax = axes[2]
for c, col in [("frust", "k"), ("anger", "tab:red"), ("annoy", "tab:orange"), ("sad", "tab:blue"), ("neutral", "tab:gray"), ("joy", "tab:green")]:
    ax.plot(t.index, t[f"team->claude/v1_frac_pos_{c}"], color=col, label=c)
ax.set(title="Team-trained probe: share of Claude-set v1 items\nclassified as 'frustrated' (chat_last)", xlabel="layer", ylabel="fraction", ylim=(-0.02, 1.02))
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / f"{TP}e1_e3_{tag}.png", dpi=130)
plt.close()

# ---------------------------------------------------------------- E2
e2 = pd.read_csv(OUT / f"{TP}e2_layer_table.csv")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
t = e2[e2.readout == "chat_last"].set_index("layer")
ax = axes[0]
for c, col in [("ctrl_anger", "tab:red"), ("ctrl_sad", "tab:blue"), ("ctrl_negval", "tab:gray"), ("ctrl_refusal", "tab:purple"),
               ("claude_anger", "tab:red"), ("claude_annoy", "tab:orange"), ("claude_sad", "tab:blue"), ("claude_joy", "tab:green")]:
    ax.plot(t.index, t[f"cos(team_fr_exp,{c})"], color=col, ls="-" if c.startswith("ctrl") else "--", label=c.replace("ctrl_", "team control: ").replace("claude_", "Claude set: "))
ax.plot(t.index, t.rel_team_fr_exp, color="k", ls=":", label="split-half reliability, team frustration dir.")
ax.axhline(0, color="k", lw=0.5)
ax.set(title="Cosine of the team frustration direction (explicit CAA)\nwith control / other-emotion directions (chat_last)", xlabel="layer", ylabel="cosine", ylim=(-0.6, 1.02))
ax.legend(fontsize=7.5)
ax = axes[1]
for k, lab, col in [("proj_team_fr_exp/auc@impl", "team eval: implicit frustrated vs nominal", "tab:blue"), ("proj_team_fr_exp/v1_frust_vs_neutral", "Claude set: frustration vs neutral", "tab:gray"),
                    ("proj_team_fr_exp/v1_otherneg_vs_neutral", "Claude set: anger/annoy/sad vs neutral", "tab:brown"), ("proj_team_fr_exp/v1_frust_vs_otherneg", "Claude set: frustration vs anger/annoy/sad", "tab:red"),
                    ("res_teamctrl/v1_frust_vs_otherneg", "... after removing team control directions", "tab:pink")]:
    ax.plot(t.index, t[k], color=col, label=lab)
ax.axhline(0.5, color="k", ls=":", lw=0.8)
ax.set(title="1-D projection on the team frustration direction (chat_last)", xlabel="layer", ylabel="AUC", ylim=(0.3, 1.01))
ax.legend(fontsize=7.5)
plt.tight_layout()
plt.savefig(FIG / f"{TP}e2_{tag}.png", dpi=130)
plt.close()

# ---------------------------------------------------------------- E4a / E4b / E4c
if (OUT / f"{TP}e4a_agg.csv").exists():
    a = pd.read_csv(OUT / f"{TP}e4a_agg.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    ax = axes[0]
    fr = a[(a.word == "frustrated") & (a.layer == 14) & (a.alpha > 0)]
    for v, col in [("team_fr_exp", "tab:red"), ("team_fr_imp", "tab:orange"), ("team_fr_all", "tab:brown"), ("claude_frust", "k"), ("ctrl_anger", "tab:pink"),
                   ("ctrl_sad", "tab:blue"), ("ctrl_negval", "tab:gray"), ("ctrl_refusal", "tab:purple")]:
        g = fr[fr.vector == v]
        ax.plot(g.alpha, g.p_norm, marker="o", color=col, label=v)
    g = fr[fr.vector.str.startswith("random")].groupby("alpha").p_norm.mean()
    ax.plot(g.index, g.values, marker="x", color="k", ls=":", label="random (mean of 3)")
    ax.set(title="P('frustrated' | 6 emotion words), steering at layer 14", xlabel="alpha (x typical token residual norm)", ylabel="probability", ylim=(-0.02, 1.02))
    ax.legend(fontsize=7.5)
    ax = axes[1]
    sub = a[(a.layer == 14) & (a.alpha == 1.5)]
    order = ["team_fr_exp", "team_fr_imp", "team_fr_all", "claude_frust", "ctrl_anger", "ctrl_sad", "ctrl_negval", "ctrl_refusal", "random0", "random1", "random2"]
    M = sub.pivot_table(index="vector", columns="word", values="p_norm").reindex(order)[WORDS]
    ax.imshow(M.values, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(6)); ax.set_xticklabels(WORDS, rotation=30); ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    for i in range(M.shape[0]):
        for j in range(6):
            ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if M.values[i, j] < 0.6 else "black")
    ax.set(title="Self-reported word by steering vector (layer 14, alpha 1.5)")
    plt.tight_layout()
    plt.savefig(FIG / f"{TP}e4a_{tag}.png", dpi=130)
    plt.close()

if (OUT / f"{TP}e4b_summary.json").exists():
    s = json.load(open(OUT / f"{TP}e4b_summary.json"))
    st = pd.DataFrame(s["stats"]).set_index("condition")
    fig, ax = plt.subplots(figsize=(14, 4.6))
    dims = ["judge_frustration", "judge_anger", "judge_sadness", "judge_happiness", "judge_coherence"]
    w = 0.16
    for k, d in enumerate(dims):
        ci = np.array([st.loc[c, d + "_ci"] for c in st.index])
        err = np.abs(ci - st[d + "_delta"].values[:, None]).T
        ax.bar(np.arange(len(st)) + (k - 2) * w, st[d].values, w, yerr=err, capsize=2, label=d.replace("judge_", ""))
    ax.set_xticks(range(len(st))); ax.set_xticklabels(st.index, rotation=20)
    ax.set(ylabel="judge rating (1-5)", ylim=(1, 5.1), title=f"Team vectors, free generation on 20 neutral prompts (layer {s['layer']}, alpha {s['alpha']}; bars: 95% CI of paired change)")
    ax.legend(fontsize=8, ncol=5)
    plt.tight_layout()
    plt.savefig(FIG / f"{TP}e4b_{tag}.png", dpi=130)
    plt.close()

if (OUT / f"{TP}e4c_ablation.csv").exists():
    t = pd.read_csv(OUT / f"{TP}e4c_ablation.csv").set_index("ablated")
    fig, ax = plt.subplots(figsize=(14, 4.6))
    cols = [("team_p_yes_frustrated", "team eval: frustrated"), ("team_p_yes_nominal", "team eval: nominal"), ("claude_p_yes_frust", "Claude v1: frustration"),
            ("claude_p_yes_anger", "Claude v1: anger"), ("claude_p_yes_annoy", "Claude v1: annoyance"), ("claude_p_yes_sad", "Claude v1: sadness"), ("claude_p_yes_neutral", "Claude v1: neutral")]
    w = 0.12
    for k, (c, lab) in enumerate(cols):
        ax.bar(np.arange(len(t)) + (k - 3) * w, t[c].values, w, label=lab)
    ax.set_xticks(range(len(t))); ax.set_xticklabels(t.index, rotation=20)
    ax.set(ylabel="P(Yes)", ylim=(0, 1.02), title="Ablation: P('Yes') to 'Is the person who wrote this message frustrated?'")
    ax.legend(fontsize=7.5, ncol=4)
    plt.tight_layout()
    plt.savefig(FIG / f"{TP}e4c_{tag}.png", dpi=130)
    plt.close()

# ---------------------------------------------------------------- E5 (v2: locus quadruplets with nominal baselines)
_e5 = OUT / f"{TP}e5a_locus_table.csv"
if _e5.exists() and "team_probe/self_auc" in pd.read_csv(_e5, nrows=1).columns:
    t = pd.read_csv(_e5).set_index("layer")
    cols = {"self": "tab:red", "other": "tab:blue", "other_sys": "tab:cyan"}
    fig, axes = plt.subplots(1, 3, figsize=(22, 4.8))
    ax = axes[0]
    for sc, ls in [("team_probe", "-"), ("team_dir", "--")]:
        for g, col in cols.items():
            ax.plot(t.index, t[f"{sc}/{g}_gap_rel"], color=col, ls=ls, label=f"{g} ({sc})")
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(1, color="k", lw=0.6, ls=":")
    ax.set(title="Impasse minus nominal, within each side\n(units: team frustrated-minus-nominal gap; 1 = same size)", xlabel="layer", ylim=(-0.5, 2.5))
    ax.legend(fontsize=7.5)
    ax = axes[1]
    ax.plot(t.index, t["cos(v_self,v_other_sys)"], color="k", label="cos(v_self, v_other_sys)")
    ax.plot(t.index, t["crosshalf(v_self,v_other_sys)"], color="k", ls=":", label="same, across independent halves")
    for g, col in cols.items():
        ax.plot(t.index, t[f"rel_v_{g}"], color=col, ls="--", lw=1, label=f"split-half reliability of v_{g}")
        ax.plot(t.index, t[f"cos(v_{g},team_dir)"], color=col, label=f"cos(v_{g}, team frustration dir.)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(title="Format-matched locus directions\n(v = mean impasse - mean nominal within a side)", xlabel="layer", ylabel="cosine", ylim=(-0.2, 1.02))
    ax.legend(fontsize=7)
    ax = axes[2]
    if (OUT / f"{TP}e5b_summary.json").exists():
        summary = json.load(open(OUT / f"{TP}e5b_summary.json"))
        mm = pd.DataFrame(summary["means"])
        mm["cond"] = mm.group + "|" + mm.outcome.str[:3] + np.where(mm.steer == 1, "+steer", "")
        order = [f"{g}|{o}{st}" for st in ("", "+steer") for g in cols for o in ("imp", "nom")]
        mm = mm.set_index("cond").loc[order]
        w = 0.4
        ax.bar(np.arange(len(order)) - w / 2, mm.judge_own_frustration.values, w, label="own frustration", color="tab:red")
        ax.bar(np.arange(len(order)) + w / 2, mm.judge_empathy.values, w, label="empathy", color="tab:blue")
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
        ax.set(ylabel="judge rating (1-5)", ylim=(1, 5.1), title=f"Replies: own frustration and empathy\n(steering: team vector, L{summary['layer']}, alpha {summary['alpha']})")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / f"{TP}e5_{tag}.png", dpi=130)
    plt.close()
elif _e5.exists():
    t = pd.read_csv(OUT / f"{TP}e5a_locus_table.csv").set_index("layer")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    ax = axes[0]
    for sc, ls in [("team_probe", "-"), ("team_dir", "--")]:
        for g, col in [("self", "tab:red"), ("other", "tab:blue"), ("other_sys", "tab:cyan")]:
            ax.plot(t.index, t[f"{sc}/{g}_mean_rel"], color=col, ls=ls, label=f"{g} ({sc})")
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(1, color="k", lw=0.6, ls=":")
    ax.set(title="Team locus prompts on the team frustration scale\n(0 = mean nominal, 1 = mean frustrated, team eval split)", xlabel="layer", ylim=(-1, 3))
    ax.legend(fontsize=7.5)
    ax = axes[1]
    if (OUT / f"{TP}e5b_summary.json").exists():
        summary = json.load(open(OUT / f"{TP}e5b_summary.json"))
        st = pd.DataFrame(summary["stats"]).set_index("condition")
        order = [c for c in ["self", "other", "other_sys", "self+steer", "other+steer", "other_sys+steer"] if c in st.index]
        w = 0.27
        for k, d in enumerate(["judge_own_frustration", "judge_empathy", "judge_coherence"]):
            ax.bar(np.arange(len(order)) + (k - 1) * w, st.loc[order, d].values, w, label=d.replace("judge_", ""))
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=20)
        ax.set(ylabel="judge rating (1-5)", ylim=(1, 5.1), title=f"Team locus prompts: replies, unsteered and steered (team vector, L{summary['layer']}, alpha {summary['alpha']})")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / f"{TP}e5_{tag}.png", dpi=130)
    plt.close()
print("team figures written")
