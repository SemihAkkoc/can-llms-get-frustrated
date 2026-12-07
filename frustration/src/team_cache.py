"""T02: cache residual-stream activations (all layers) for the team dataset.
  team_core      : context + completion as a user message -> chat_last / text_mean / text_last (same readouts as the Claude set)
  team_controls  : same format; refusal pairs additionally as a real user/assistant exchange (readouts over the assistant text)
  team_locus     : multi-turn transcripts -> state at the assistant-start token (the slot where the model would reply)"""
import argparse, json, time
import numpy as np, pandas as pd, torch
import common as C, tracker
import teamcfg as TC
TP = TC.P

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()
OUTD = C.ACTS / C.slug(args.model)
OUTD.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def conv_readouts(tok, model, convs, targets, bs=16):
    """Readouts over the span of `target` inside a rendered conversation; 'end' = last token of the rendered prompt."""
    bs = C.batch_limit(bs)
    out = {"end": [], "text_mean": [], "text_last": []}
    for b in range(0, len(convs), bs):
        prompts = [C.chat(tok, m, add_generation_prompt=m[-1]["role"] != "assistant") for m in convs[b:b + bs]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        enc = enc.to(model.device)
        hs = torch.stack(model.model(**enc, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states, 1).float()
        B, NL, T, D = hs.shape
        span = torch.zeros(B, T)
        last = torch.zeros(B, dtype=torch.long)
        for i, (p, t) in enumerate(zip(prompts, targets[b:b + bs])):
            s0, s1 = C.rendered_text_span(p, t)
            inside = (offs[i, :, 0] >= s0) & (offs[i, :, 1] <= s1) & (offs[i, :, 1] > offs[i, :, 0]) & enc.attention_mask[i].cpu().bool()
            span[i] = inside.float()
            last[i] = int(torch.nonzero(inside)[-1])
        m = span.to(hs.device)[:, None, :, None]
        out["text_mean"].append(((hs * m).sum(2) / m.sum(2)).cpu().numpy())
        idx = last.to(hs.device).view(-1, 1, 1, 1).expand(-1, NL, 1, D)
        out["text_last"].append(hs.gather(2, idx)[:, :, 0, :].cpu().numpy())
        idx = (enc.attention_mask.sum(1) - 1).view(-1, 1, 1, 1).expand(-1, NL, 1, D)
        out["end"].append(hs.gather(2, idx)[:, :, 0, :].cpu().numpy())
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def check(name, R):
    bad = int(sum((~np.isfinite(v)).sum() for v in R.values()))
    ratio = {k: float(np.linalg.norm(v[:, v.shape[1] // 2], axis=1).max() / np.median(np.linalg.norm(v[:, v.shape[1] // 2], axis=1))) for k, v in R.items()}
    assert bad == 0, (name, bad)
    assert max(ratio.values()) < 5, (name, ratio)
    return bad, ratio


with tracker.Run(TC.rid("02"), {"model": args.model, "dtype": "float32", "batch": C.batch_limit(args.batch), "core/controls readouts": "chat_last, text_mean, text_last (text = context + completion as user message)",
                         "refusal_chat": "user/assistant exchange, readouts over assistant text", "locus": "assistant-start token after the transcript; model-specific chat adaptation", **C.compatibility_metadata(args.model)}) as run:
    t0 = time.time()
    tok, model = C.load_model(args.model)
    core = pd.read_csv(C.DATA / f"{TP}core.csv")
    R, nm = C.text_readouts(tok, model, list(core.text), batch_size=args.batch)
    _, r1 = check("core", R)
    np.savez(OUTD / f"{TP}core.npz", ids=core.id.values.astype(str), **{k: v.astype(np.float16) for k, v in R.items()})

    ct = pd.read_csv(C.DATA / f"{TP}controls.csv").fillna("")
    R2, nm2 = C.text_readouts(tok, model, list(ct.text), batch_size=args.batch)
    _, r2 = check("controls", R2)
    ref = ct[ct.asst_msg != ""]
    R3 = conv_readouts(tok, model, [[{"role": "user", "content": u}, {"role": "assistant", "content": a}] for u, a in zip(ref.user_msg, ref.asst_msg)], list(ref.asst_msg), bs=min(args.batch, 16))
    np.savez(OUTD / f"{TP}controls.npz", ids=ct.id.values.astype(str), **{k: v.astype(np.float16) for k, v in R2.items()},
             refchat_ids=ref.id.values.astype(str), **{f"refchat_{k}": v.astype(np.float16) for k, v in R3.items()})

    lc = [json.loads(l) for l in open(C.DATA / f"{TP}locus.jsonl")]
    prompts = [C.chat(tok, r["messages"], add_generation_prompt=True) for r in lc]
    H, _ = C.hidden_states(tok, model, prompts, batch_size=min(args.batch, 12))
    _, r4 = check("locus", {"end": H})
    np.savez(OUTD / f"{TP}locus.npz", H=H.astype(np.float16), pair_id=np.array([r["pair_id"] for r in lc]), side=np.array([r["side"] for r in lc]),
             variant=np.array([r["variant"] for r in lc]), outcome=np.array([r.get("outcome", "impasse") for r in lc]))
    print("core", R["chat_last"].shape, "massive text tokens", nm, r1, "| controls", nm2, r2, "| locus", H.shape, r4, "| secs", round(time.time() - t0))
    run.summary = (f"team_core {R['chat_last'].shape[0]} texts, team_controls {len(ct)} (+{len(ref)} refusal as real chat), team_locus {H.shape[0]} prompts; "
                   f"{R['chat_last'].shape[1]} layers (incl. embeddings) x {R['chat_last'].shape[2]}; non-finite 0; massive-activation text tokens {nm + nm2}; max/median norm {max(list(r1.values()) + list(r2.values()) + list(r4.values())):.2f}; {time.time()-t0:.0f}s")
    run.outputs = [f"frustration/acts/{C.slug(args.model)}/{TP}core.npz", f"frustration/acts/{C.slug(args.model)}/{TP}controls.npz",
                   f"frustration/acts/{C.slug(args.model)}/{TP}locus.npz"]
