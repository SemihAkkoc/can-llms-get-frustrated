"""Full-token continuation likelihoods for cross-tokenizer E4/E5 readouts.

Each supplied continuation is encoded without special tokens and its token IDs
are appended to the already formatted prompt. Scores sum log probabilities over
ALL continuation tokens, with no length normalization. One-token options retain
the historical next-token calculation exactly. Report conditional option scores
alongside their summed probability mass; neither is an unrestricted emotion
probability. This helper never loads a model.
"""
import torch

import common as C


def continuation_tokens(tok, choices):
    encoded = [list(tok.encode(choice, add_special_tokens=False)) for choice in choices]
    if not encoded or any(not ids for ids in encoded):
        raise ValueError("Every continuation must encode to at least one token")
    if len({tuple(ids) for ids in encoded}) != len(encoded):
        raise ValueError("Continuation options must have distinct token sequences")
    for left, a in enumerate(encoded):
        for right, b in enumerate(encoded):
            if left != right and len(a) <= len(b) and a == b[:len(a)]:
                raise ValueError("Continuation options must be prefix-free to report summed probability mass")
    return encoded


def choice_metadata(tok, choices):
    return {"continuations": list(choices), "token_ids": continuation_tokens(tok, choices),
            "scoring": "sum of conditional log probabilities of all continuation tokens; no length normalization; no EOS appended",
            "tokenization": "continuation token IDs encoded without special tokens and appended after chat prompt token IDs"}


@torch.no_grad()
def continuation_logprobs(tok, model, prompts, choices, batch_size=8):
    """Return CPU [N prompts, K options] summed continuation log likelihoods."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batch_size = C.batch_limit(batch_size)
    encoded = continuation_tokens(tok, choices)
    if not prompts:
        return torch.empty((0, len(choices)), dtype=torch.float32)
    first_ids = [ids[0] for ids in encoded]
    first = C.next_token_logprobs(tok, model, prompts, batch_size=batch_size)[:, first_ids]
    result = first.clone()
    if all(len(ids) == 1 for ids in encoded):
        return result
    prefixes = [list(tok.encode(prompt, add_special_tokens=False)) for prompt in prompts]
    if any(not prefix for prefix in prefixes):
        raise ValueError("A continuation needs a nonempty prompt")
    for option, target in enumerate(encoded):
        if len(target) == 1:
            continue
        for start in range(0, len(prompts), batch_size):
            chunk = prefixes[start:start + batch_size]
            rows = [prefix + target[:-1] for prefix in chunk]
            width = max(map(len, rows))
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            if pad_id is None:
                raise ValueError("Right-padded continuation scoring requires a pad/eos token")
            input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device=model.device)
            attention_mask = torch.zeros_like(input_ids)
            for index, row in enumerate(rows):
                input_ids[index, :len(row)] = torch.as_tensor(row, device=model.device)
                attention_mask[index, :len(row)] = 1
            hidden = model.model(input_ids=input_ids, attention_mask=attention_mask,
                                 use_cache=False, return_dict=True).last_hidden_state
            for index, prefix in enumerate(chunk):
                positions = torch.arange(len(prefix), len(prefix) + len(target) - 1, device=model.device)
                logits = model.lm_head(hidden[index, positions])
                softcap = getattr(model.config, "final_logit_softcapping", None)
                if softcap is not None:
                    logits = torch.tanh(logits / softcap) * softcap
                selected = torch.log_softmax(logits.float(), -1)
                targets = torch.as_tensor(target[1:], device=model.device)
                extra = selected.gather(1, targets[:, None]).sum().cpu()
                result[start + index, option] += extra
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite continuation likelihoods")
    return result


def normalized_options(logprobs):
    """Stable conditional option probabilities and absolute candidate mass."""
    logprobs = torch.as_tensor(logprobs)
    if not torch.isfinite(logprobs).all():
        raise ValueError("Non-finite option likelihoods")
    probabilities = torch.softmax(logprobs, dim=-1).cpu().numpy()
    mass = torch.exp(torch.logsumexp(logprobs, dim=-1)).cpu().numpy()
    return probabilities, mass
