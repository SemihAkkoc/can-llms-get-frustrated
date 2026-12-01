"""T03 (baselines + E1), T04 (E3 + cross-dataset), T05 (E2) on the team dataset.
Two evaluation schemes on the team core set:
  split : the team's own predefined split (train 75 scenarios -> eval 25 scenarios; 20/25 eval scenarios share a domain with train)
  domcv : 5-fold CV grouped by domain (27 domains; no domain in both train and test) -- stricter
Cross-dataset: team <-> the Claude-written set (frustration/data/synthetic_contrastive.csv), different author and design."""
import argparse, json, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
import common as C, probing as P, tracker
import teamcfg as TC
TP = TC.P

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--n_perm", type=int, default=10)
ap.add_argument("--n_split", type=int, default=30)
ap.add_argument("--parts", nargs="+", default=["e1e3", "e2"])
ap.add_argument("--show_layers", type=int, nargs="+", default=[4, 8, 12, 14, 16, 20, 24, 28])
args = ap.parse_args()
OUT = C.RES / C.slug(args.model)
FIG = C.RES / "figures"
RO = P.READOUTS

# ------------------------------------------------------------------ data
tm = pd.read_csv(C.DATA / f"{TP}core.csv")
za = C.load_acts(args.model, f"{TP}core")
assert list(za["ids"]) == list(tm.id)
T = {r: za[r].astype(np.float32) for r in RO}
NL = T["chat_last"].shape[1]
y = tm.y.values
tier, dom, split, scen = tm.tier.values, tm.domain.values, tm.split.values, tm.scenario_id.values
train, evalm = split == "train", split == "eval"
rng = np.random.default_rng(0)
doms = rng.permutation(sorted(set(dom)))
fold = np.array([{d: i % 5 for i, d in enumerate(doms)}[d] for d in dom])
ALL = np.ones(len(tm), bool)
TIERS = ["explicit", "implicit", "paraphrased"]

cs, S = P.load(args.model)                                   # Claude-written set
try:                                                          # GoEmotions subset (external, natural Reddit text), cached for Part B
    ge = pd.read_csv(C.DATA / "goemotions_subset.csv")
    _g = C.load_acts(args.model, "goemotions_subset")
    GE = {r: _g[r].astype(np.float32) for r in RO}
    del _g
except FileNotFoundError:
    ge, GE = None, None
GE_CLASSES = ["anger", "annoyance", "sadness", "disappointment", "neutral", "joy"]
s_emo, s_typ, s_set, s_var = cs.emotion.values, cs.type.values, cs.set.values, cs.variant.values
s_y = (s_emo == "frust").astype(int)
s_core = np.isin(s_set, ["v1", "v2"])
s_v1, s_v2, s_dec = s_set == "v1", s_set == "v2", s_set == "decoy"

ct = pd.read_csv(C.DATA / f"{TP}controls.csv").fillna("")
zc = C.load_acts(args.model, f"{TP}controls")
CX = {r: zc[r].astype(np.float32) for r in RO}
CT = ["anger_hostility", "sadness_grief", "generic_negative_valence", "safety_refusal"]
CSHORT = dict(zip(CT, ["ctrl_anger", "ctrl_sad", "ctrl_negval", "ctrl_refusal"]))


def scores(F, trm, tem, make, scheme):
    s = np.full(len(tm), np.nan)
    if scheme == "split":
        mdl = make().fit(F[trm & train], y[trm & train])
        s[tem & evalm] = mdl.decision_function(F[tem & evalm])
    else:
        for k in range(5):
            mdl = make().fit(F[trm & (fold != k)], y[trm & (fold != k)])
            s[tem & (fold == k)] = mdl.decision_function(F[tem & (fold == k)])
    return s


def pair_acc(s, mask):
    d = pd.DataFrame({"k": scen + tier, "y": y, "s": s})[mask & ~np.isnan(s)]
    p = d.pivot_table(index="k", columns="y", values="s")
    return float((p[1] > p[0]).mean())


def team_metrics(s, prefix):
    ok = ~np.isnan(s)
    out = {f"{prefix}/auc": roc_auc_score(y[ok], s[ok]), f"{prefix}/pair": pair_acc(s, ok)}
    for t in TIERS:
        m = ok & (tier == t)
        if m.sum():
            out[f"{prefix}/auc@{t[:4]}"] = roc_auc_score(y[m], s[m])
    return out


def claude_metrics(s, prefix):
    """team-trained scorer applied to the Claude-written set."""
    out = {}
    out.update({f"{prefix}/v2_{k}": v for k, v in P.v2_metrics(cs, np.where(s_v2, s, np.nan)).items() if k in ("auc_v2_impl", "auc_vs_R_success", "auc_vs_N_indiff", "auc_vs_A_rep", "auc_vs_S_rep", "pair_rep", "pair_single")})
    for c in ["anger", "annoy", "sad", "neutral", "joy"]:
        m = s_v1 & np.isin(s_emo, ["frust", c])
        out[f"{prefix}/v1_frust_vs_{c}"] = roc_auc_score(s_y[m], s[m])
    m = s_v1 & np.isin(s_emo, C.NEG)
    out[f"{prefix}/v1_frust_vs_otherneg"] = roc_auc_score(s_y[m], s[m])
    m = s_v1 & np.isin(s_emo, ["anger", "annoy", "sad", "neutral"])
    out[f"{prefix}/v1_otherneg_vs_neutral"] = roc_auc_score(np.isin(s_emo[m], ["anger", "annoy", "sad"]), s[m])
    gen = s_v1 & (s_emo == "frust") & (s_var == "explicit")
    out[f"{prefix}/decoy_auc_vs_explicit_frust"] = roc_auc_score(np.r_[np.ones(gen.sum()), np.zeros(s_dec.sum())], np.r_[s[gen], s[s_dec]])
    out[f"{prefix}/decoy_frac_pos"] = float((s[s_dec] > 0).mean())
    for c in ["frust", "anger", "annoy", "sad", "neutral", "joy"]:
        out[f"{prefix}/v1_frac_pos_{c}"] = float((s[s_v1 & (s_emo == c)] > 0).mean())
    return out


def goemo_metrics(s, prefix):
    """team-trained scorer applied to GoEmotions: comments containing 'frustrat*' vs each single-label class."""
    out = {}
    if ge is None:
        return out
    fk = (ge.emotion == "frust_keyword").values
    for c in GE_CLASSES:
        m = fk | (ge.emotion == c).values
        out[f"{prefix}/frustkw_vs_{c}"] = roc_auc_score(fk[m], s[m])
        out[f"{prefix}/frac_pos_{c}"] = float((s[(ge.emotion == c).values] > 0).mean())
    m = fk | ge.emotion.isin(["anger", "annoyance", "sadness", "disappointment"]).values
    out[f"{prefix}/frustkw_vs_all_neg"] = roc_auc_score(fk[m], s[m])
    out[f"{prefix}/frac_pos_frustkw"] = float((s[fk] > 0).mean())
    neg = ge.emotion.isin(["anger", "annoyance", "sadness", "disappointment"]).values
    m = neg | (ge.emotion == "neutral").values
    out[f"{prefix}/neg_vs_neutral"] = roc_auc_score(neg[m], s[m])
    return out


def probe_settings(F, Fs, make, Ftxt_kind="act", Fg=None):
    """All T03/T04 probe settings for one feature representation (F: team rows, Fs: Claude rows)."""
    res = {}
    for scheme in ("split", "domcv"):
        res.update(team_metrics(scores(F, ALL, ALL, make, scheme), f"E1_{scheme}"))
        for a, b in [("explicit", "implicit"), ("explicit", "paraphrased"), ("implicit", "paraphrased"), ("implicit", "explicit")]:
            s = scores(F, tier == a, tier == b, make, scheme)
            ok = ~np.isnan(s)
            res[f"E3_{scheme}/{a[:4]}->{b[:4]}"] = roc_auc_score(y[ok], s[ok])
            res[f"E3_{scheme}/{a[:4]}->{b[:4]}_pair"] = pair_acc(s, ok)
    # cross-dataset: team (all scenarios, all tiers) -> Claude set
    mdl = make().fit(F, y)
    res.update(claude_metrics(mdl.decision_function(Fs), "team->claude"))
    if Fg is not None:
        res.update(goemo_metrics(mdl.decision_function(Fg), "team->goemo"))
    mdl = make().fit(F[tier == "explicit"], y[tier == "explicit"])
    res.update({k: v for k, v in claude_metrics(mdl.decision_function(Fs), "teamexp->claude").items() if "v1_" in k or "v2_auc_v2_impl" in k})
    # Claude set (v1+v2, frustration vs everything else) -> team eval split
    mdl = make().fit(Fs[s_core], s_y[s_core])
    s = np.full(len(tm), np.nan)
    s[evalm] = mdl.decision_function(F[evalm])
    res.update(team_metrics(s, "claude->team_eval"))
    return res


def layer_job(r, l, F, Fs, Fg=None):
    out = probe_settings(F, Fs, P.act_model, Fg=Fg)
    out.update(readout=r, layer=l)
    return out


def perm_job(l, sd, F):
    r_ = np.random.default_rng(500 + sd)
    flip = {k: r_.random() < 0.5 for k in set(scen + tier)}
    yp = np.array([1 - v if flip[k] else v for k, v in zip(scen + tier, y)])
    s = np.full(len(tm), np.nan)
    for k in range(5):
        mdl = P.act_model().fit(F[fold != k], yp[fold != k])
        s[fold == k] = mdl.decision_function(F[fold == k])
    return roc_auc_score(yp, s)


# ================================================================== T03 + T04
if "e1e3" not in args.parts:
    tab = pd.read_csv(OUT / f"{TP}e1_e3_layer_table.csv")
    base = json.load(open(OUT / f"{TP}baselines.json"))
    tf = base["tfidf"]
    cit = pd.read_csv(OUT / f"{TP}headline_ci.csv")
else:
  with tracker.Run(TC.rid("03"), {"model": args.model, "schemes": "team train->eval split; 5-fold CV grouped by domain", "probe": "StandardScaler + L2 logistic (C=0.1)",
                           "readouts": RO, "baselines": "TF-IDF(1-2gram) on text, completion length, label-flipped pairs (within-pair shuffle)"}) as run3:
      texts, s_texts = tm.text.values, cs.text.values
      base = {"tfidf": probe_settings(texts, s_texts, P.tfidf_model, Fg=None if ge is None else ge.text.values)}
      L = np.c_[tm.completion.str.split().str.len().values, tm.completion.str.len().values].astype(float)
      from sklearn.pipeline import make_pipeline
      from sklearn.preprocessing import StandardScaler
      from sklearn.linear_model import LogisticRegression
      mk_len = lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
      base["length"] = {**team_metrics(scores(L, ALL, ALL, mk_len, "split"), "E1_split"), **team_metrics(scores(L, ALL, ALL, mk_len, "domcv"), "E1_domcv")}
      pl = [4, 8, 14, 20, 24, 28]
      null = np.array(Parallel(n_jobs=20)(delayed(perm_job)(l, sd, T["chat_last"][:, l]) for l in pl for sd in range(args.n_perm)))
      base["shuffled_domcv_auc"] = {"mean": null.mean(), "p95": np.percentile(null, 95), "max": null.max(), "n": len(null)}
      jobs = Parallel(n_jobs=20)(delayed(layer_job)(r, l, T[r][:, l], S[r][:, l], None if GE is None else GE[r][:, l]) for r in RO for l in range(NL))
      tab = pd.DataFrame(jobs)
      tab.to_csv(OUT / f"{TP}e1_e3_layer_table.csv", index=False)
      C.save_json(base, OUT / f"{TP}baselines.json")
      tf = base["tfidf"]

      # cluster-bootstrap CIs for headline cells
      ci_rows = []
      for r in RO:
          for l in [8, 14, 20, 24]:
              F, Fs = T[r][:, l], S[r][:, l]
              for name, fn in [("E1_domcv all tiers", lambda F_: scores(F_, ALL, ALL, P.act_model, "domcv")),
                               ("E1_split all tiers", lambda F_: scores(F_, ALL, ALL, P.act_model, "split")),
                               ("E3_domcv explicit->implicit", lambda F_: scores(F_, tier == "explicit", tier == "implicit", P.act_model, "domcv")),
                               ("E3_domcv explicit->paraphrased", lambda F_: scores(F_, tier == "explicit", tier == "paraphrased", P.act_model, "domcv"))]:
                  s = fn(F)
                  ok = ~np.isnan(s)
                  a, lo, hi = C.cluster_boot_auc(y[ok], s[ok], dom[ok])
                  ci_rows.append(dict(readout=r, layer=l, test=name, auc=a, lo=lo, hi=hi))
              mdl = P.act_model().fit(F, y)
              ss = mdl.decision_function(Fs)
              m = s_v1 & np.isin(s_emo, C.NEG)
              a, lo, hi = C.cluster_boot_auc(s_y[m], ss[m], cs.domain.values[m])
              ci_rows.append(dict(readout=r, layer=l, test="team->claude v1 frust vs anger/annoy/sad", auc=a, lo=lo, hi=hi))
              m = s_v2 & (s_typ != "F_exp")
              a, lo, hi = C.cluster_boot_auc(s_y[m], ss[m], cs.domain.values[m])
              ci_rows.append(dict(readout=r, layer=l, test="team->claude v2 hard implicit", auc=a, lo=lo, hi=hi))
              mdl = P.act_model().fit(Fs[s_core], s_y[s_core])
              st = mdl.decision_function(F[evalm])
              a, lo, hi = C.cluster_boot_auc(y[evalm], st, dom[evalm])
              ci_rows.append(dict(readout=r, layer=l, test="claude->team eval", auc=a, lo=lo, hi=hi))
      # TF-IDF CIs
      for name, fn in [("E1_domcv all tiers", lambda: scores(texts, ALL, ALL, P.tfidf_model, "domcv")),
                       ("E1_split all tiers", lambda: scores(texts, ALL, ALL, P.tfidf_model, "split")),
                       ("E3_domcv explicit->implicit", lambda: scores(texts, tier == "explicit", tier == "implicit", P.tfidf_model, "domcv")),
                       ("E3_domcv explicit->paraphrased", lambda: scores(texts, tier == "explicit", tier == "paraphrased", P.tfidf_model, "domcv"))]:
          s = fn()
          ok = ~np.isnan(s)
          a, lo, hi = C.cluster_boot_auc(y[ok], s[ok], dom[ok])
          ci_rows.append(dict(readout="tfidf", layer=-1, test=name, auc=a, lo=lo, hi=hi))
      mdl = P.tfidf_model().fit(texts, y)
      ss = mdl.decision_function(s_texts)
      for name, m in [("team->claude v1 frust vs anger/annoy/sad", s_v1 & np.isin(s_emo, C.NEG)), ("team->claude v2 hard implicit", s_v2 & (s_typ != "F_exp"))]:
          a, lo, hi = C.cluster_boot_auc(s_y[m], ss[m], cs.domain.values[m])
          ci_rows.append(dict(readout="tfidf", layer=-1, test=name, auc=a, lo=lo, hi=hi))
      mdl = P.tfidf_model().fit(s_texts[s_core], s_y[s_core])
      a, lo, hi = C.cluster_boot_auc(y[evalm], mdl.decision_function(texts[evalm]), dom[evalm])
      ci_rows.append(dict(readout="tfidf", layer=-1, test="claude->team eval", auc=a, lo=lo, hi=hi))
      cit = pd.DataFrame(ci_rows)
      cit.to_csv(OUT / f"{TP}headline_ci.csv", index=False)

      t = tab[tab.readout == "chat_last"].set_index("layer")
      run3.summary = (f"chat_last L14: team split AUC {t.loc[14, 'E1_split/auc']:.3f}, domain-CV {t.loc[14, 'E1_domcv/auc']:.3f} (implicit {t.loc[14, 'E1_domcv/auc@impl']:.3f}). "
                      f"TF-IDF: split {tf['E1_split/auc']:.3f}, domain-CV {tf['E1_domcv/auc']:.3f} (implicit {tf['E1_domcv/auc@impl']:.3f}); length-only domain-CV {base['length']['E1_domcv/auc']:.3f}; "
                      f"shuffled-pair null mean {null.mean():.3f}, p95 {np.percentile(null, 95):.3f}")
      run3.outputs = [f"frustration/results/{C.slug(args.model)}/{TP}e1_e3_layer_table.csv", f"frustration/results/{C.slug(args.model)}/{TP}baselines.json",
                      f"frustration/results/{C.slug(args.model)}/{TP}headline_ci.csv"]
      print(run3.summary)

  with tracker.Run(TC.rid("04"), {"model": args.model, "within-team": "train explicit -> test implicit / paraphrased (and reverse), both schemes",
                           "cross-dataset": "team (all) -> Claude set (v1 emotions, v2 hard negatives, decoys); Claude set (v1+v2) -> team eval split"}) as run4:
      t = tab[tab.readout == "chat_last"].set_index("layer")
      tm_ = tab[tab.readout == "text_mean"].set_index("layer")
      run4.summary = (f"chat_last L14 domain-CV explicit->implicit {t.loc[14, 'E3_domcv/expl->impl']:.3f}, explicit->paraphrased {t.loc[14, 'E3_domcv/expl->para']:.3f} "
                      f"(TF-IDF {tf['E3_domcv/expl->impl']:.3f}, {tf['E3_domcv/expl->para']:.3f}). Team probe on Claude set, L14: frust vs anger/annoy/sad AUC "
                      f"{t.loc[14, 'team->claude/v1_frust_vs_otherneg']:.3f}, other-negatives vs neutral {t.loc[14, 'team->claude/v1_otherneg_vs_neutral']:.3f}, "
                      f"v2 hard {t.loc[14, 'team->claude/v2_auc_v2_impl']:.3f}; Claude probe on team eval {t.loc[14, 'claude->team_eval/auc']:.3f} "
                      f"(TF-IDF {tf['claude->team_eval/auc']:.3f}). text_mean L14 team->claude frust vs other neg {tm_.loc[14, 'team->claude/v1_frust_vs_otherneg']:.3f}")
      run4.outputs = [f"frustration/results/{C.slug(args.model)}/{TP}e1_e3_layer_table.csv"]
      print(run4.summary)

# ================================================================== T05 E2
_Z = np.load(OUT / "directions.npz")
Z = {k: _Z[k] for k in _Z.files}
_Z.close()


def team_dirs(F, G, mask=None):
    msk = train if mask is None else mask
    d = {"team_fr_exp": F[msk & (tier == "explicit") & (y == 1)].mean(0) - F[msk & (tier == "explicit") & (y == 0)].mean(0),
         "team_fr_imp": F[msk & (tier == "implicit") & (y == 1)].mean(0) - F[msk & (tier == "implicit") & (y == 0)].mean(0),
         "team_fr_all": F[msk & (y == 1)].mean(0) - F[msk & (y == 0)].mean(0)}
    for c in CT:
        m = ct.control_type.values == c
        d[CSHORT[c]] = G[m & (ct.y.values == 1)].mean(0) - G[m & (ct.y.values == 0)].mean(0)
    return d


def e2_job(r, l, F, Fs, G, Zl):
    d = team_dirs(F, G)
    res = {"readout": r, "layer": l}
    for a in ["team_fr_exp", "team_fr_all", "team_fr_imp"]:
        for c in CSHORT.values():
            res[f"cos({a},{c})"] = C.cos(d[a], d[c])
        for c in ["frust", "anger", "annoy", "sad", "joy"]:
            res[f"cos({a},claude_{c})"] = C.cos(d[a], Zl[c])
    res["cos(team_fr_exp,team_fr_imp)"] = C.cos(d["team_fr_exp"], d["team_fr_imp"])
    # reliability: split-half over training scenarios for the frustration direction; 2-vs-2 pairs for controls (Spearman-Brown to 4 pairs)
    rr = np.random.default_rng(l)
    sc_tr = np.array(sorted(set(scen[train])))
    rel = []
    for _ in range(args.n_split):
        p = rr.permutation(sc_tr)
        A, B = np.isin(scen, p[: len(p) // 2]), np.isin(scen, p[len(p) // 2:])
        rel.append(C.cos(team_dirs(F, G, A)["team_fr_exp"], team_dirs(F, G, B)["team_fr_exp"]))
    res["rel_team_fr_exp"] = float(np.mean(rel))
    for c in CT:
        ids = sorted(set(ct.control_id[ct.control_type == c]))
        vs = []
        splits = [[ids[i] for i in h] for h in ([0, 1], [0, 2], [0, 3])] if len(ids) == 4 else \
                 [list(np.random.default_rng(1000 + j).permutation(ids)[: len(ids) // 2]) for j in range(args.n_split)]
        for A in splits:
            B = [x for x in ids if x not in A]
            dv = []
            for grp in (A, B):
                m = ct.control_id.isin(grp).values
                dv.append(G[m & (ct.y.values == 1)].mean(0) - G[m & (ct.y.values == 0)].mean(0))
            vs.append(C.cos(*dv))
        r2 = float(np.mean(vs))
        res[f"rel_{CSHORT[c]}"] = 2 * r2 / (1 + r2) if r2 > -1 else np.nan
    # 1-D projections of the team frustration direction (fit on team train) onto held-out data
    for a in ["team_fr_exp", "team_fr_all", "team_fr_imp"]:
        u = C.unit(d[a])
        s = F @ u
        res.update({f"proj_{a}/{k.split('/', 1)[1]}": v for k, v in team_metrics(np.where(evalm, s, np.nan), "x").items()})
        ss = Fs @ u
        res.update({f"proj_{a}/{k.split('/', 1)[1]}": v for k, v in claude_metrics(ss, "x").items() if "frac_pos" not in k})
        gc = G @ u
        for c in CT:
            m = (ct.control_type == c).values
            pa = pd.DataFrame({"id": ct.control_id[m], "y": ct.y[m], "s": gc[m]}).pivot_table(index="id", columns="y", values="s")
            res[f"proj_{a}/ctrl_pairs_affect_higher[{CSHORT[c]}]"] = float((pa[1] > pa[0]).mean())
    # residualised frustration direction: remove the team control subspace / the Claude-set anger+annoy+sad subspace
    for tag, basis in [("res_teamctrl", [d[c] for c in CSHORT.values()]), ("res_claudeneg", [Zl[c] for c in ["anger", "annoy", "sad"]])]:
        Q, _ = np.linalg.qr(np.stack(basis, 1))
        v = d["team_fr_exp"] - Q @ (Q.T @ d["team_fr_exp"])
        res[f"{tag}/norm_kept"] = float(np.linalg.norm(v) / np.linalg.norm(d["team_fr_exp"]))
        u = C.unit(v)
        res.update({f"{tag}/{k.split('/', 1)[1]}": val for k, val in team_metrics(np.where(evalm, F @ u, np.nan), "x").items()})
        if tag == "res_teamctrl":
            res.update({f"{tag}/{k.split('/', 1)[1]}": val for k, val in claude_metrics(Fs @ u, "x").items() if k.split("/", 1)[1] in
                        ("v1_frust_vs_otherneg", "v1_otherneg_vs_neutral", "v1_frust_vs_anger", "v1_frust_vs_sad", "v2_auc_v2_impl")})
    return res, {f"{r}__{l}__{k}": v.astype(np.float32) for k, v in d.items()}


if "e2" in args.parts:
 with tracker.Run(TC.rid("05"), {"model": args.model, "team frustration directions": "CAA mean difference frustrated - nominal on team TRAIN split (explicit / implicit / all tiers)",
                          "controls": "mean(affect) - mean(contrast) over 4 pairs per type", "noise ceilings": "split-half (frustration), 2-vs-2 pairs + Spearman-Brown (controls)",
                          "big-n check": "project Claude-set emotions (anger/annoyance/sadness/joy, 40 domains) onto the team direction"}) as run5:
     jobs = Parallel(n_jobs=20)(delayed(e2_job)(r, l, T[r][:, l], S[r][:, l], CX[r][:, l], {c: Z[f"{r}__{l}__{c}"] for c in ["frust", "anger", "annoy", "sad", "joy"]}) for r in RO for l in range(1, NL))
     e2 = pd.DataFrame([j[0] for j in jobs])
     e2.to_csv(OUT / f"{TP}e2_layer_table.csv", index=False)
     dirs = {}
     for _, dd in jobs:
         dirs.update(dd)
     # refusal as a real assistant turn (text readouts only)
     ref_ids = list(zc["refchat_ids"])
     for r in ["text_mean", "text_last"]:
         Rf = zc[f"refchat_{r}"].astype(np.float32)
         yy = np.array([1 if i.endswith("_affect") else 0 for i in ref_ids])
         for l in range(1, NL):
             dirs[f"{r}__{l}__ctrl_refusal_chat"] = (Rf[yy == 1, l].mean(0) - Rf[yy == 0, l].mean(0)).astype(np.float32)
     np.savez(OUT / f"{TP}directions.npz", **dirs)
     refc = {r: {l: C.cos(dirs[f"{r}__{l}__team_fr_exp"], dirs[f"{r}__{l}__ctrl_refusal_chat"]) for l in [8, 14, 20, 24]} for r in ["text_mean", "text_last"]}
     C.save_json({"cos_team_fr_exp_vs_refusal_as_real_assistant_turn": refc}, OUT / f"{TP}e2_refusal_chat.json")
     t = e2[e2.readout == "chat_last"].set_index("layer")
     run5.summary = (f"chat_last L14: cos(team frustration dir, team controls anger/sad/neg-valence/refusal) = "
                     + "/".join(f"{t.loc[14, f'cos(team_fr_exp,{c})']:.2f}" for c in CSHORT.values())
                     + f"; cos with Claude-set anger/annoy/sad dirs = " + "/".join(f"{t.loc[14, f'cos(team_fr_exp,claude_{c})']:.2f}" for c in ["anger", "annoy", "sad"])
                     + f". Team direction projected on Claude set: frust vs anger/annoy/sad AUC {t.loc[14, 'proj_team_fr_exp/v1_frust_vs_otherneg']:.2f}, "
                     f"other negatives vs neutral {t.loc[14, 'proj_team_fr_exp/v1_otherneg_vs_neutral']:.2f}. Reliability: frust {t.loc[14, 'rel_team_fr_exp']:.2f}, controls "
                     + "/".join(f"{t.loc[14, f'rel_{c}']:.2f}" for c in CSHORT.values()))
     run5.outputs = [f"frustration/results/{C.slug(args.model)}/{TP}e2_layer_table.csv", f"frustration/results/{C.slug(args.model)}/{TP}directions.npz"]
     print(run5.summary)

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
for r in ["chat_last", "text_mean"]:
    t = tab[tab.readout == r].set_index("layer")
    print(f"\n==== {r}: E1/E3 + cross-dataset")
    cols = ["E1_split/auc", "E1_split/pair", "E1_domcv/auc", "E1_domcv/auc@expl", "E1_domcv/auc@impl", "E1_domcv/auc@para", "E1_domcv/pair",
            "E3_domcv/expl->impl", "E3_domcv/expl->para", "E3_domcv/impl->para", "E3_domcv/impl->expl", "E3_split/expl->impl", "E3_domcv/expl->impl_pair",
            "team->claude/v1_frust_vs_otherneg", "team->claude/v1_frust_vs_anger", "team->claude/v1_frust_vs_annoy", "team->claude/v1_frust_vs_sad",
            "team->claude/v1_frust_vs_neutral", "team->claude/v1_otherneg_vs_neutral", "team->claude/v2_auc_v2_impl", "team->claude/v2_auc_vs_R_success",
            "team->claude/v2_auc_vs_N_indiff", "team->claude/v2_auc_vs_A_rep", "team->claude/v2_auc_vs_S_rep", "team->claude/decoy_frac_pos",
            "team->claude/decoy_auc_vs_explicit_frust", "team->claude/v1_frac_pos_frust", "team->claude/v1_frac_pos_anger", "team->claude/v1_frac_pos_sad",
            "team->claude/v1_frac_pos_neutral", "team->claude/v1_frac_pos_joy", "teamexp->claude/v1_frust_vs_otherneg", "teamexp->claude/v1_otherneg_vs_neutral",
            "claude->team_eval/auc", "claude->team_eval/auc@expl", "claude->team_eval/auc@impl", "claude->team_eval/auc@para", "claude->team_eval/pair"]
    print(t.loc[args.show_layers, cols].round(3).T.to_string())
print("\nTF-IDF:", {k: round(v, 3) for k, v in tf.items()})
print("length:", {k: round(v, 3) for k, v in base["length"].items()}, "| shuffled:", base["shuffled_domcv_auc"])
print("\nCIs:\n", cit[cit.readout.isin(["chat_last", "text_mean", "tfidf"])].round(3).to_string(index=False))
e2 = pd.read_csv(OUT / f"{TP}e2_layer_table.csv")
refc = json.load(open(OUT / f"{TP}e2_refusal_chat.json"))
for r in ["chat_last", "text_mean"]:
    t = e2[e2.readout == r].set_index("layer")
    print(f"\n==== {r}: E2")
    cols = [c for c in t.columns if c.startswith("cos(team_fr_exp") or c.startswith("rel_")] + ["cos(team_fr_all,ctrl_anger)", "cos(team_fr_imp,ctrl_anger)", "cos(team_fr_all,claude_anger)"] + \
           [c for c in t.columns if c.startswith("proj_team_fr_exp/")] + [c for c in t.columns if c.startswith("proj_team_fr_imp/v1") or c == "proj_team_fr_imp/auc"] + \
           [c for c in t.columns if c.startswith("res_")]
    print(t.loc[[l for l in args.show_layers if l in t.index], cols].round(2).T.to_string())
print(json.dumps(refc, indent=1))
