"""Validate a new model's chat formatting, residual readouts, and interventions.

This is a technical smoke test, not an emotion experiment. Run before caching.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

import common as C
import tracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    out = C.RES / C.slug(args.model)
    out.mkdir(parents=True, exist_ok=True)
    with tracker.Run("P00", {"model": args.model, "purpose": "technical preflight", "dtype": "float32"}) as run:
        start = time.time()
        tok, model = C.load_model(args.model)
        if model.device.type == "cpu":
            raise RuntimeError("Replication preflight requires an accelerator; CPU fallback would make the full run impractical")
        texts = ["  The upload failed again after I applied every documented fix.\n",
                 "The upload completed successfully on the first attempt."]
        readouts, anomalous = C.text_readouts(tok, model, texts, batch_size=2)
        single, _ = C.text_readouts(tok, model, texts[:1], batch_size=1)
        for name, values in readouts.items():
            if not np.isfinite(values).all():
                raise ValueError("Non-finite preflight readout: " + name)
            if not np.allclose(values[:1], single[name], atol=1e-3, rtol=1e-3):
                raise ValueError("Batch-dependent preflight readout: " + name)
        locus = [json.loads(line) for line in (C.DATA / "team2_locus.jsonl").read_text().splitlines()]
        rendered = [C.chat(tok, row["messages"]) for row in locus]
        if not all(isinstance(p, str) and p for p in rendered):
            raise ValueError("A locus transcript rendered as empty text")
        prompt = C.chat(tok, [{"role": "user", "content": "Write one short sentence about a tree."}])
        baseline = C.next_token_logprobs(tok, model, [prompt], batch_size=1)
        nl = len(C.layers_of(model))
        direction = C.unit(np.random.default_rng(723).normal(size=model.config.hidden_size).astype(np.float32))
        with C.steer(model, nl, direction, 0.1):
            steered = C.next_token_logprobs(tok, model, [prompt], batch_size=1)
        with C.ablate(model, {nl: direction}):
            ablated = C.next_token_logprobs(tok, model, [prompt], batch_size=1)
        if not all(torch.isfinite(x).all() for x in [baseline, steered, ablated]):
            raise ValueError("Non-finite logits during intervention smoke test")
        if torch.equal(baseline, steered):
            raise ValueError("Final-layer steering had no effect")
        response = C.generate(tok, model, [prompt], max_new_tokens=8)[0]
        core = pd.read_csv(C.DATA / "team2_core.csv")
        core["tokens"] = [len(tok.encode(t, add_special_tokens=False)) for t in core.completion]
        parity = {}
        for tier, rows in core.groupby("tier"):
            paired = rows.pivot(index="scenario_id", columns="y", values="tokens")
            gap = (paired[1] - paired[0]).abs()
            parity[tier] = {"pairs": len(gap), "over_3_tokens": int((gap > 3).sum()), "max_gap": int(gap.max())}
        report = {"model": args.model, "revision": getattr(model.config, "_commit_hash", None),
                  "compatibility": C.compatibility_metadata(model),
                  "device": str(model.device), "dtype": str(next(model.parameters()).dtype),
                  "layers": nl, "hidden_size": model.config.hidden_size,
                  "readout_shape": list(readouts["chat_last"].shape),
                  "finite_readouts": True, "single_vs_batch_match": True,
                  "anomalous_text_tokens": anomalous, "locus_prompts_rendered": len(rendered),
                  "final_steering_max_logprob_change": float((steered - baseline).abs().max()),
                  "final_ablation_max_logprob_change": float((ablated - baseline).abs().max()),
                  "technical_generation": response, "team_core_completion_token_parity": parity,
                  "seconds": time.time() - start}
        C.save_json(report, out / "preflight.json")
        print(json.dumps(report, indent=2), flush=True)
        run.summary = f"Technical preflight passed: {nl} blocks, d={model.config.hidden_size}, finite and batch-consistent readouts; {len(rendered)} locus transcripts rendered."
        run.outputs = [str((out / "preflight.json").relative_to(C.ROOT.parent))]


if __name__ == "__main__":
    main()
