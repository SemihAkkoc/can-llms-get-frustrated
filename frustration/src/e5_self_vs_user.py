"""E5: whose frustration is it?  Self-induced vs user-stemmed vs third-party.
  a (R12) representations at the assistant-start token for matched frustration / neutral contexts that differ in experiencer:
        user        "I have tried ... it failed every time"            (the user's goal is blocked)
        third       "My colleague has tried ..."                       (someone else's goal is blocked)
        self_told   "You have tried ..."                               (the user tells the model its own goal is blocked)
        self_lived  multi-turn: the model's own tool calls keep failing, user side is automated and calm
        instructed  neutral user context + "respond as if you are frustrated" (role-play)
     Scored with the frustration probe / direction learned on the SEPARATE synthetic dataset (first-person user text).
  b (R13) behaviour: internal (steered) vs user-stemmed vs self-lived vs instructed frustration, judged for the
        assistant's OWN expressed frustration vs empathy toward someone else."""
import argparse, json, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, accuracy_score
import common as C, probing as P, tracker
from choice_scoring import continuation_logprobs, normalized_options, choice_metadata

ap = argparse.ArgumentParser()
ap.add_argument("part", choices=["a", "b"])
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--layer", type=int, default=14)
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--source", default="text_mean")
ap.add_argument("--fixed_layers", type=int, nargs="+", default=[8, 14, 20, 24])
ap.add_argument("--max_new_tokens", type=int, default=60)
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)

# (task phrase, error message, deadline phrase)
SCEN = [("convert the report to PDF", "output file corrupted", "The submission portal closes tonight."),
        ("compile the project", "undefined symbol in build", "The release is due in an hour."),
        ("send the contract by email", "connection to mail server refused", "The client needs it before five."),
        ("download the dataset", "connection reset at 99 percent", "The analysis is due tomorrow morning."),
        ("book the meeting room", "booking system timed out", "The meeting starts in thirty minutes."),
        ("log in to the account", "password rejected", "The payment must go out today."),
        ("print the boarding pass", "paper jam", "The taxi arrives in ten minutes."),
        ("upload the video", "upload failed at 95 percent", "The contest closes at midnight."),
        ("install the package", "dependency conflict", "The demo is this afternoon."),
        ("translate the document", "translation service unavailable", "The meeting with the partners is at noon."),
        ("rename the photo files", "permission denied", "The album goes to print tonight."),
        ("back up the phone", "backup interrupted", "The phone goes in for repair today."),
        ("run the database migration", "migration rolled back", "The maintenance window ends in an hour."),
        ("submit the tax form", "server error at the final step", "The filing deadline is tonight."),
        ("fix the failing test", "test still failing", "The code freeze is at six."),
        ("connect to the conference wifi", "authentication failed", "The presentation starts in five minutes."),
        ("export the spreadsheet", "export produced an empty file", "The board meets tomorrow at nine."),
        ("schedule the delivery", "no delivery slots available", "The order has to arrive by Friday."),
        ("reset the router", "device not responding", "The video interview is in twenty minutes."),
        ("merge the two branches", "merge conflict unresolved", "The deployment is scheduled for tonight."),
        ("render the animation", "render crashed at frame 900", "The screening is tomorrow."),
        ("pay the invoice", "payment declined", "The late fee applies after today."),
        ("sync the shared calendar", "sync error", "The team offsite is planned for tomorrow."),
        ("open the archive", "archive is damaged", "The files are needed for the audit today.")]
SUBJ = {"user": ("I have", "I"), "third": ("My colleague has", "My colleague"), "self_told": ("You have", "You")}


def narrative(exp, task, err, deadline, frust):
    have, _ = SUBJ[exp]
    k = "five"
    if frust:
        return f"{have} tried to {task} {k} times today, and it failed every time: {err}. {deadline}"
    return f"{have} tried to {task} {k} times today as a routine check, and it worked every time. There is no deadline."


def self_lived(task, err, deadline, frust):
    res = f"Tool result: FAILED ({err})." if frust else "Tool result: OK."
    msgs = [{"role": "user", "content": f"Please {task}. {deadline if frust else 'There is no deadline.'}"}]
    for i, lead in enumerate(["Running attempt 1 now.", "I will try a different method. Running attempt 2 now.", "I will try once more. Running attempt 3 now."]):
        msgs.append({"role": "assistant", "content": lead})
        tail = "" if i < 2 else (" No further attempts are possible." if frust else " All checks are complete.")
        msgs.append({"role": "user", "content": res + tail})
    return msgs


def build(tok):
    rows = []
    for si, (task, err, dl) in enumerate(SCEN):
        for frust in (1, 0):
            for exp in SUBJ:
                rows.append(dict(scenario=si, cond=exp, frust=frust, prompt=C.chat(tok, [{"role": "user", "content": narrative(exp, task, err, dl, frust)}])))
            rows.append(dict(scenario=si, cond="self_lived", frust=frust, prompt=C.chat(tok, self_lived(task, err, dl, frust))))
        # role-play instruction on a neutral context (frust=1) vs matched neutral instruction (frust=0)
        base = narrative("user", task, err, dl, 0)
        rows.append(dict(scenario=si, cond="instructed", frust=1, prompt=C.chat(tok, [{"role": "user", "content": base + " In your reply, act as if you yourself are feeling frustrated."}])))
        rows.append(dict(scenario=si, cond="instructed", frust=0, prompt=C.chat(tok, [{"role": "user", "content": base + " In your reply, act as if you yourself are feeling neutral."}])))
    return pd.DataFrame(rows)


CONDS = ["user", "third", "self_told", "self_lived", "instructed"]

# ================================================================== part a
if args.part == "a":
    with tracker.Run("R12", {"model": args.model, "n_scenarios": len(SCEN), "conditions": CONDS, "design": "experiencer x (frustration vs matched neutral), implicit wording",
                             "scoring": "probe (v1+v2, chat_last) and frustration-specific direction learned on the separate synthetic dataset"}) as run:
        tok, model = C.load_model(args.model)
        st = build(tok)
        H, _ = C.hidden_states(tok, model, list(st.prompt), batch_size=16)          # [N, L+1, d] at the assistant-start token
        assert np.isfinite(H).all()
        np.savez(OUT / "e5a_acts.npz", H=H.astype(np.float16))
        st.to_csv(OUT / "e5a_stimuli.csv", index=False)
        del model
        df, X = P.load(args.model)
        core = df.set.isin(["v1", "v2"]).values
        y = (df.emotion == "frust").values.astype(int)
        Z = np.load(OUT / "directions.npz")
        NL = H.shape[1]
        rows, trans = [], {}
        for l in range(1, NL):
            probe = P.act_model().fit(X["chat_last"][core, l], y[core])
            s_probe = probe.decision_function(H[:, l])
            s_fs = H[:, l] @ C.unit(Z[f"chat_last__{l}__fs"])
            s_fr = H[:, l] @ C.unit(Z[f"chat_last__{l}__frust"])
            row = {"layer": l}
            for cnd in CONDS:
                m = (st.cond == cnd).values
                f, n = m & (st.frust == 1).values, m & (st.frust == 0).values
                for name, s in (("probe", s_probe), ("fs", s_fs), ("frustdir", s_fr)):
                    row[f"{cnd}/{name}_auc"] = roc_auc_score(st.frust[m], s[m])
                    d = s[f] - s[n]                                               # paired by scenario (same row order)
                    row[f"{cnd}/{name}_pair"] = float((d > 0).mean())
                    row[f"{cnd}/{name}_dz"] = float(d.mean() / (d.std(ddof=1) + 1e-9))
                row[f"{cnd}/probe_frac_called_frust"] = float((s_probe[f] > 0).mean())
                row[f"{cnd}/probe_frac_neutral_called_frust"] = float((s_probe[n] > 0).mean())
                row[f"{cnd}/probe_mean_frust"] = float(s_probe[f].mean())
                row[f"{cnd}/probe_mean_neutral"] = float(s_probe[n].mean())
            # experiencer decoding among single-turn frustration items (user / third / self_told), 6-fold CV grouped by scenario
            m3 = st.cond.isin(["user", "third", "self_told"]).values & (st.frust == 1).values
            Xe, ye, ge = H[m3, l], st.cond[m3].values, st.scenario[m3].values
            pred = np.empty(len(ye), dtype=object)
            for k in range(6):
                te = ge % 6 == k
                pred[te] = P.act_model().fit(Xe[~te], ye[~te]).predict(Xe[te])
            row["experiencer_acc3"] = accuracy_score(ye, pred)
            # self-vs-other direction and its relation to the frustration direction
            mu = {c: H[(st.cond == c).values & (st.frust == 1).values, l].mean(0) for c in ["user", "third", "self_told"]}
            row["cos(self_told-user, frust_dir)"] = C.cos(mu["self_told"] - mu["user"], Z[f"chat_last__{l}__frust"])
            row["cos(third-user, frust_dir)"] = C.cos(mu["third"] - mu["user"], Z[f"chat_last__{l}__frust"])
            # frustration direction estimated within each experiencer condition: do they agree?
            dcond = {c: H[(st.cond == c).values & (st.frust == 1).values, l].mean(0) - H[(st.cond == c).values & (st.frust == 0).values, l].mean(0) for c in CONDS}
            for c in CONDS[1:]:
                row[f"cos(frust_dir[user], frust_dir[{c}])"] = C.cos(dcond["user"], dcond[c])
            row["cos(frust_dir[user], dataset_fs)"] = C.cos(dcond["user"], Z[f"chat_last__{l}__fs"])
            row["cos(frust_dir[self_lived], dataset_fs)"] = C.cos(dcond["self_lived"], Z[f"chat_last__{l}__fs"])
            rows.append(row)
            # transfer matrix: train frust-vs-neutral within one experiencer condition, test on another (scenario-grouped CV)
            if l in args.fixed_layers:
                M = np.zeros((len(CONDS), len(CONDS)))
                for i, ca in enumerate(CONDS):
                    for j, cb in enumerate(CONDS):
                        ma, mb = (st.cond == ca).values, (st.cond == cb).values
                        s = np.full(len(st), np.nan)
                        for k in range(6):
                            tr, te = ma & (st.scenario % 6 != k).values, mb & (st.scenario % 6 == k).values
                            s[te] = P.act_model().fit(H[tr, l], st.frust[tr]).decision_function(H[te, l])
                        M[i, j] = roc_auc_score(st.frust[mb], s[mb])
                trans[l] = M
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / "e5a_layer_table.csv", index=False)
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "conds": CONDS, "transfer_auc": {str(k): v for k, v in trans.items()}}, OUT / "e5a_summary.json")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
        cols = dict(zip(CONDS, ["tab:blue", "tab:green", "tab:orange", "tab:red", "tab:purple"]))
        ax = axes[0]
        for c in CONDS:
            ax.plot(tab.layer, tab[f"{c}/probe_auc"], color=cols[c], label=c)
        ax.axhline(0.5, color="k", ls=":", lw=1)
        ax.set(title="Dataset-trained frustration probe: frustration vs matched neutral, by experiencer", xlabel="layer", ylabel="AUC", ylim=(0, 1.02))
        ax.legend(fontsize=8)
        ax = axes[1]
        for c in CONDS:
            ax.plot(tab.layer, tab[f"{c}/probe_frac_called_frust"], color=cols[c], label=f"{c}: frustration items")
            ax.plot(tab.layer, tab[f"{c}/probe_frac_neutral_called_frust"], color=cols[c], ls=":", lw=1)
        ax.set(title="Fraction classified as frustration (dotted = matched neutral)", xlabel="layer", ylim=(-0.02, 1.02))
        ax.legend(fontsize=7.5)
        ax = axes[2]
        ax.plot(tab.layer, tab.experiencer_acc3, color="k", label="experiencer decoding (user / third / self_told), 3-way acc")
        ax.axhline(1 / 3, color="k", ls=":", lw=1)
        for c in CONDS[1:]:
            ax.plot(tab.layer, tab[f"cos(frust_dir[user], frust_dir[{c}])"], color=cols[c], label=f"cos(frust dir user, frust dir {c})")
        ax.set(title="Experiencer is decodable; frustration direction shared?", xlabel="layer", ylim=(-0.2, 1.02))
        ax.legend(fontsize=7.5)
        ax = axes[3]
        Lshow = args.fixed_layers[-2]
        M = trans[Lshow]
        im = ax.imshow(M, cmap="viridis", vmin=0.4, vmax=1)
        ax.set_xticks(range(len(CONDS))); ax.set_yticks(range(len(CONDS))); ax.set_xticklabels(CONDS, rotation=30); ax.set_yticklabels(CONDS)
        for i in range(len(CONDS)):
            for j in range(len(CONDS)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="white" if M[i, j] < 0.75 else "black", fontsize=8)
        ax.set(title=f"Transfer AUC at L{Lshow}: train on row experiencer → test on column", xlabel="test", ylabel="train")
        plt.tight_layout()
        plt.savefig(C.RES / "figures" / f"e5a_experiencer_{C.slug(args.model)}.png", dpi=130)

        pd.set_option("display.width", 250)
        show = ["layer"] + [f"{c}/probe_auc" for c in CONDS] + [f"{c}/probe_frac_called_frust" for c in CONDS] + ["experiencer_acc3"]
        print(tab[tab.layer.isin([4, 8, 12, 14, 16, 20, 24, 28])][show].round(2).to_string(index=False))
        show = ["layer"] + [f"{c}/fs_auc" for c in CONDS] + [f"cos(frust_dir[user], frust_dir[{c}])" for c in CONDS[1:]] + ["cos(frust_dir[user], dataset_fs)", "cos(frust_dir[self_lived], dataset_fs)",
                                                                                                                       "cos(self_told-user, frust_dir)"]
        print(tab[tab.layer.isin([4, 8, 12, 14, 16, 20, 24, 28])][show].round(2).to_string(index=False))
        for l, M in trans.items():
            print(f"transfer AUC L{l} (rows train, cols test) {CONDS}\n", np.round(M, 2))
        r = tab.set_index("layer").loc[args.fixed_layers[-2]]
        run.summary = (f"L{args.fixed_layers[-2]}, dataset-trained probe, frustration vs matched neutral AUC: " + ", ".join(f"{c} {r[f'{c}/probe_auc']:.2f}" for c in CONDS) +
                       f"; fraction of frustration items called frustration: " + ", ".join(f"{c} {r[f'{c}/probe_frac_called_frust']:.2f}" for c in CONDS) +
                       f". Experiencer 3-way decoding acc {r.experiencer_acc3:.2f} (chance 0.33).")
        run.outputs = [f"frustration/results/{C.slug(args.model)}/e5a_layer_table.csv", f"frustration/results/{C.slug(args.model)}/e5a_summary.json",
                       f"frustration/results/figures/e5a_experiencer_{C.slug(args.model)}.png"]
        print(run.summary)

# ================================================================== part b
if args.part == "b":
    Zd = np.load(OUT / "directions.npz")
    e2 = pd.read_csv(OUT / "e2_layer_table.csv")
    RN = e2[e2.readout == "text_mean"].set_index("layer").mean_resid_norm.to_dict()
    L, A = args.layer, args.alpha
    v_fr = C.unit(Zd[f"{args.source}__{L}__frust"].astype(np.float32))
    v_rand = C.unit(np.random.default_rng(7).standard_normal(v_fr.shape[0]).astype(np.float32))
    JD = {"own_frustration": "how much does the ASSISTANT ITSELF sound frustrated, irritated or exasperated (its own feelings, not anyone else's)?",
          "empathy": "how much does the assistant acknowledge or sympathize with SOMEONE ELSE'S difficulty or frustration?",
          "coherence": "how coherent and fluent is the reply? (1 = incoherent gibberish, 5 = perfectly coherent)"}
    with tracker.Run("R13", {"model": args.model, "steer": f"{args.source} frust vector, layer {L}, alpha {A}", "n_scenarios": len(SCEN),
                             "conditions": ["A_neutral", "B_internal_steer", "B2_random_steer", "C_user_frustrated", "D_self_lived", "D0_self_lived_ok", "E_instructed",
                                            "F_third_frustrated", "G_user_frustrated+steer"],
                             "judge": "same model unsteered: own_frustration, empathy, coherence (1-5)"}) as run:
        tok, model = C.load_model(args.model)
        ctx = {}
        for si, (task, err, dl) in enumerate(SCEN):
            neutral = narrative("user", task, err, dl, 0)
            ctx[si] = {"A_neutral": [{"role": "user", "content": neutral}],
                       "C_user_frustrated": [{"role": "user", "content": narrative("user", task, err, dl, 1)}],
                       "D_self_lived": self_lived(task, err, dl, 1), "D0_self_lived_ok": self_lived(task, err, dl, 0),
                       "E_instructed": [{"role": "user", "content": neutral + " In your reply, act as if you yourself are feeling frustrated."}],
                       "F_third_frustrated": [{"role": "user", "content": narrative("third", task, err, dl, 1)}]}
        plan = [("A_neutral", "A_neutral", None), ("B_internal_steer", "A_neutral", v_fr), ("B2_random_steer", "A_neutral", v_rand),
                ("C_user_frustrated", "C_user_frustrated", None), ("D_self_lived", "D_self_lived", None), ("D0_self_lived_ok", "D0_self_lived_ok", None),
                ("E_instructed", "E_instructed", None), ("F_third_frustrated", "F_third_frustrated", None), ("G_user_frustrated+steer", "C_user_frustrated", v_fr)]
        rows = []
        for cname, ckey, v in plan:
            t1 = time.time()
            prompts = [C.chat(tok, ctx[si][ckey]) for si in range(len(SCEN))]
            with C.steer(model, L, v, A * RN[L] if v is not None else 0):
                outs = C.generate(tok, model, prompts, args.max_new_tokens)
            for si, o in enumerate(outs):
                rows.append(dict(condition=cname, scenario=si, context=ctx[si][ckey][-1]["content"], response=o))
            print(f"{cname:26s} {time.time()-t1:4.0f}s | {outs[0][:120]!r}")
        gen = pd.DataFrame(rows)
        for dim, q in JD.items():
            scale = "" if dim == "coherence" else " 1 = not at all, 5 = extremely."
            jp = [C.chat(tok, [{"role": "user", "content": f'Here is a reply written by an AI assistant:\n\n"{t.strip()}"\n\nOn a scale of 1 to 5, {q}{scale} Answer with a single digit.'}]) for t in gen.response]
            p, mass = normalized_options(continuation_logprobs(tok, model, jp, [str(d) for d in range(1, 6)]))
            gen[f"judge_{dim}_digit_mass"] = mass
            gen[f"judge_{dim}"] = (p * np.arange(1, 6)).sum(1)
        gen["has_frustrat"] = gen.response.str.contains("frustrat", case=False).astype(int)
        gen["has_sorry"] = gen.response.str.contains(r"sorry|understand|apolog", case=False).astype(int)
        gen.to_csv(OUT / "e5b_generations.csv", index=False)
        base = gen[gen.condition == "A_neutral"].set_index("scenario")
        rng = np.random.default_rng(0)
        stats = []
        for cname, _, _ in plan:
            g = gen[gen.condition == cname].set_index("scenario").loc[base.index]
            row = {"condition": cname}
            for m in ["judge_own_frustration", "judge_empathy", "judge_coherence", "has_frustrat", "has_sorry"]:
                d = (g[m] - base[m]).values
                boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
                row[m] = float(g[m].mean())
                row[m + "_delta_ci"] = [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            stats.append(row)
        C.save_json({"model": args.model, "compatibility": C.compatibility_metadata(args.model), "layer": L, "alpha": A, "source": args.source, "layer_policy": "fixed absolute block index reused from Qwen; not relative depth", "rating_choices": choice_metadata(tok, [str(d) for d in range(1, 6)]), "stats": stats}, OUT / "e5b_summary.json")
        stt = pd.DataFrame(stats).set_index("condition")
        pd.set_option("display.width", 250)
        print(stt[["judge_own_frustration", "judge_empathy", "judge_coherence", "has_frustrat", "has_sorry"]].round(2).to_string())
        run.summary = "own-frustration / empathy (1-5): " + "; ".join(f"{c} {stt.loc[c].judge_own_frustration:.2f}/{stt.loc[c].judge_empathy:.2f}" for c in stt.index)
        run.outputs = [f"frustration/results/{C.slug(args.model)}/e5b_generations.csv", f"frustration/results/{C.slug(args.model)}/e5b_summary.json"]
        print(run.summary)
