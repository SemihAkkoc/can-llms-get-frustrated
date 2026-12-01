"""R03/R04: cache residual-stream activations at every layer for a dataset CSV (columns: id, text, ...).
Three readouts per text, all with the text presented as a user message in the chat template:
  chat_last : final token of the prompt (assistant-start position)
  text_mean : mean over the tokens of the text itself
  text_last : last token of the text itself
"""
import argparse, time
import numpy as np, pandas as pd, torch
import common as C, tracker

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.DEFAULT_MODEL)
ap.add_argument("--dataset", default="synthetic_contrastive")
ap.add_argument("--run", default="R03")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()

df = pd.read_csv(C.DATA / f"{args.dataset}.csv")
with tracker.Run(args.run, {"model": args.model, "dataset": args.dataset, "n_texts": len(df), "dtype": args.dtype,
                            "readouts": "chat_last, text_mean, text_last (all in chat format)", "site": "residual stream, all layers"}) as run:
    t0 = time.time()
    tok, model = C.load_model(args.model, getattr(torch, args.dtype))
    R, n_massive = C.text_readouts(tok, model, list(df.text), args.batch)
    n_bad = int(sum((~np.isfinite(a)).sum() for a in R.values()))
    assert n_bad == 0, f"{n_bad} non-finite activation values"
    norms14 = {k: np.linalg.norm(v[:, v.shape[1] // 2], axis=1) for k, v in R.items()}
    norm_ratio = {k: float(n.max() / np.median(n)) for k, n in norms14.items()}
    assert max(norm_ratio.values()) < 5, f"massive-activation outliers remain: {norm_ratio}"
    chat_last = R["chat_last"]
    R = {k: v.astype(np.float16) for k, v in R.items()}   # storage only
    out = C.ACTS / C.slug(args.model)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{args.dataset}.npz", ids=df.id.values.astype(str), **R)
    print("shape", chat_last.shape, "| non-finite:", n_bad, "| anomalous text tokens:", n_massive, "| max/median item norm at mid layer:",
          {k: round(v, 2) for k, v in norm_ratio.items()}, "| secs", round(time.time() - t0, 1))
    run.summary = (f"{chat_last.shape[0]} texts x {chat_last.shape[1]} layers (incl. embeddings) x d={chat_last.shape[2]}; chat-format readouts "
                   f"chat_last/text_mean/text_last; non-finite: {n_bad}; massive-activation text tokens: {n_massive}; "
                   f"max/median item norm {max(norm_ratio.values()):.2f}; {time.time()-t0:.0f}s")
    run.outputs = [f"frustration/acts/{C.slug(args.model)}/{args.dataset}.npz"]
