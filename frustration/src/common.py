"""Shared helpers: model loading, activation extraction, steering/ablation hooks, probe utilities."""
import json, contextlib, os
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, ACTS = ROOT / "data", ROOT / "results", ROOT / "acts"
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
EMOS = ["frust", "anger", "annoy", "sad", "neutral", "joy"]
NEG = ["frust", "anger", "annoy", "sad"]


def slug(model_name):
    return model_name.split("/")[-1].lower()


def device():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def load_model(name=DEFAULT_MODEL, dtype=torch.float32):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    revision = os.environ.get("FRUSTRATION_MODEL_REVISION")
    revision_kwargs = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(name, **revision_kwargs)
    tok.padding_side = "right"   # NOTE: left padding yields NaNs on MPS (any dtype); right padding verified identical to unpadded
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, low_cpu_mem_usage=True, **revision_kwargs).to(device()).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def layers_of(model):
    return model.model.layers  # Qwen2 / Llama / Gemma all expose model.model.layers


def batch_limit(requested):
    """Optional process-wide cap for memory-constrained new-model runs."""
    if requested <= 0:
        raise ValueError("batch_size must be positive")
    cap = os.environ.get("FRUSTRATION_BATCH_SIZE")
    if cap is None:
        return requested
    cap = int(cap)
    if cap <= 0:
        raise ValueError("FRUSTRATION_BATCH_SIZE must be positive")
    return min(requested, cap)


def bos_text(tok):
    """A sequence-start token for raw-text inputs (absorbs the first-position attention-sink artefact)."""
    return tok.bos_token or tok.eos_token or ""


def chat(tok, messages, add_generation_prompt=True, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    if _gemma_chat(tok):
        msgs = _gemma_messages(msgs)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)


def _gemma_chat(tok):
    """Identify Gemma's user/model-only template without changing native Qwen/Llama chat."""
    name = str(getattr(tok, "name_or_path", "")).lower()
    template = str(getattr(tok, "chat_template", ""))
    return "gemma" in name or ("<start_of_turn>" in template and "System role not supported" in template)


def _gemma_messages(messages):
    """Lossless text adaptation for Gemma 2's alternating user/model roles.

    System instructions become an initial user instruction (merged with the first
    user message when present). Tool observations become labeled user messages;
    assistant tool-call narration remains assistant text. This is a prompt-format
    adaptation, not native tool execution, and is recorded in run metadata.
    """
    result = []
    for message in messages:
        role, content = message["role"], message["content"]
        if not isinstance(content, str):
            raise TypeError("The experiment chat adapter accepts text-only messages")
        if role == "system":
            role, content = "user", "System instruction:\n" + content
        elif role == "tool":
            role, content = "user", "Tool output:\n" + content
        elif role not in {"user", "assistant"}:
            raise ValueError("Unsupported experiment message role: " + role)
        if not result and role == "assistant":
            raise ValueError("Gemma conversations need an initial user instruction")
        if result and result[-1]["role"] == role:
            result[-1]["content"] += "\n\n" + content
        else:
            result.append({"role": role, "content": content})
    if not result:
        raise ValueError("Cannot render an empty conversation")
    return result


def compatibility_metadata(model_or_name):
    """Record differences that matter when comparing new runs with historical Qwen."""
    config = getattr(model_or_name, "config", None)
    model_type = getattr(config, "model_type", "")
    name = str(getattr(config, "_name_or_path", model_or_name)).lower()
    gemma = model_type == "gemma2" or "gemma-2" in name
    corrected_final = model_type in {"gemma2", "llama"} or gemma or "llama" in name
    return {
        "hidden_state_convention": "Hugging Face: embeddings, intermediate block outputs, final state after model final norm",
        "final_layer_intervention": "final norm output (matches final hidden state)" if corrected_final else "legacy final block output (Qwen reproduction)",
        "chat_format": "Gemma adapter v1: system instruction in initial user turn; labeled tool outputs as user turns; adjacent same roles merged" if gemma else "native tokenizer chat template",
    }


def intervention_module(model, layer):
    """Module whose output matches HF hidden_states[layer], with Qwen legacy retained."""
    blocks = layers_of(model)
    if not 1 <= layer <= len(blocks):
        raise ValueError(f"Intervention layer must be in 1..{len(blocks)}, got {layer}")
    if layer == len(blocks) and getattr(model.config, "model_type", "") in {"llama", "gemma2"}:
        return model.model.norm
    return blocks[layer - 1]


def rendered_text_span(prompt, text):
    """Find source content in a rendered chat, tolerating template boundary trim.

    Prefer the exact source string, preserving historical Qwen token spans. Gemma's
    template strips leading/trailing whitespace; only when the exact source is
    absent, locate its stripped form. Stored text and token IDs are not changed.
    """
    if not text:
        raise ValueError("Cannot locate an empty text span")
    try:
        start = prompt.rindex(text)
        return start, start + len(text)
    except ValueError:
        trimmed = text.strip()
        if not trimmed:
            raise ValueError("Rendered text span contains only whitespace")
        try:
            start = prompt.rindex(trimmed)
        except ValueError as error:
            raise ValueError("Source content is absent from rendered chat, even after boundary whitespace trim") from error
        return start, start + len(trimmed)


@torch.no_grad()
def hidden_states(tok, model, prompts, batch_size=32, pool_from=None):
    """HF hidden states (0 = embeddings, intermediate l = block l, final = post-final-norm).
    Returns last[N, L+1, d] (final real token) and mean[N, L+1, d] (mean over tokens >= pool_from[i], default: skip 1st token)."""
    batch_size = batch_limit(batch_size)
    last, mean = [], []
    for b in range(0, len(prompts), batch_size):
        chunk = prompts[b:b + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)   # right padded
        # The backbone provides identical hidden states without allocating [B,T,V]
        # logits, particularly important for Gemma's 256k-token vocabulary.
        out = model.model(**enc, output_hidden_states=True, use_cache=False, return_dict=True)
        hs = torch.stack(out.hidden_states, dim=1).float()            # [B, L+1, T, d]
        mask = enc.attention_mask.clone()
        n_tok = mask.sum(1)
        for i in range(len(chunk)):                                    # drop leading tokens from the pooling mask
            skip = 1 if pool_from is None else int(pool_from[b + i])
            mask[i, :skip] = 0
        m = mask[:, None, :, None].float()
        mean.append(((hs * m).sum(2) / m.sum(2).clamp(min=1)).cpu().numpy().astype(np.float32))
        idx = (n_tok - 1).view(-1, 1, 1, 1).expand(-1, hs.shape[1], 1, hs.shape[3])
        last.append(hs.gather(2, idx)[:, :, 0, :].cpu().numpy().astype(np.float32))
    return np.concatenate(last), np.concatenate(mean)


@torch.no_grad()
def text_readouts(tok, model, texts, batch_size=32, system=None):
    """Clean readouts for a text presented as a user message in the chat template.
    (Raw text without the chat scaffold makes Qwen put 'massive activations' -- norms 20-150x normal -- on arbitrary
    content tokens; inside the chat template that sink lands on the system prompt and content tokens are clean.)
      chat_last : final token of the prompt (assistant-start position)
      text_mean : mean over the tokens of the text itself
      text_last : last token of the text itself
    Returns dict of [N, L+1, d] float32 arrays plus the number of anomalous (>5x median norm) text tokens found."""
    batch_size = batch_limit(batch_size)
    out = {"chat_last": [], "text_mean": [], "text_last": []}
    n_massive = 0
    for b in range(0, len(texts), batch_size):
        chunk = texts[b:b + batch_size]
        prompts = [chat(tok, [{"role": "user", "content": t}], system=system) for t in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        enc = enc.to(model.device)
        hs = torch.stack(model.model(**enc, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states, dim=1).float()     # [B, L+1, T, d]
        B, NL, T, D = hs.shape
        span = torch.zeros(B, T)
        last_text = torch.zeros(B, dtype=torch.long)
        for i, (t, p) in enumerate(zip(chunk, prompts)):
            s0, s1 = rendered_text_span(p, t)
            inside = (offs[i, :, 0] >= s0) & (offs[i, :, 1] <= s1) & (offs[i, :, 1] > offs[i, :, 0]) & enc.attention_mask[i].cpu().bool()
            assert inside.sum() > 0, t
            span[i] = inside.float()
            last_text[i] = int(torch.nonzero(inside)[-1])
        span = span.to(hs.device)
        mid = hs[:, NL // 2].norm(dim=-1)                                                          # [B, T]
        med = torch.stack([mid[i][span[i] > 0].median() for i in range(B)])
        n_massive += int(((mid > 5 * med[:, None]) & (span > 0)).sum())
        m = span[:, None, :, None]
        out["text_mean"].append(((hs * m).sum(2) / m.sum(2)).cpu().numpy())
        idx = (enc.attention_mask.sum(1) - 1).view(-1, 1, 1, 1).expand(-1, NL, 1, D)
        out["chat_last"].append(hs.gather(2, idx)[:, :, 0, :].cpu().numpy())
        idx = last_text.to(hs.device).view(-1, 1, 1, 1).expand(-1, NL, 1, D)
        out["text_last"].append(hs.gather(2, idx)[:, :, 0, :].cpu().numpy())
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}, n_massive


# ---------------------------------------------------------------- interventions
@contextlib.contextmanager
def steer(model, layer, vec, coeff):
    """Add coeff * vec at hidden-state layer `layer`, all positions.

    Final Llama/Gemma state is post-final-norm; historical Qwen retains its raw
    final-block intervention for reproduction. Intermediate layers are block outputs.
    """
    if coeff == 0 or vec is None:
        yield
        return
    v = (coeff * torch.as_tensor(vec)).to(model.device, dtype=next(model.parameters()).dtype)

    def hook(mod, inp, out):
        if isinstance(out, tuple):
            return (out[0] + v,) + tuple(out[1:])
        return out + v
    h = intervention_module(model, layer).register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@contextlib.contextmanager
def ablate(model, dirs):
    """Directional ablation: at the output of every block l, remove the component along unit vector dirs[l] (dict or [L+1,d])."""
    hooks = []
    dt = next(model.parameters()).dtype
    for li, block in enumerate(layers_of(model), start=1):
        d = dirs[li] if not isinstance(dirs, dict) else dirs.get(li)
        if d is None:
            continue
        u = torch.as_tensor(d, dtype=torch.float32)
        u = (u / u.norm()).to(model.device, dtype=dt)

        def hook(mod, inp, out, u=u):
            x = out[0] if isinstance(out, tuple) else out
            x = x - (x @ u)[..., None] * u
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
        hooks.append(intervention_module(model, li).register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def generate(tok, model, prompts, max_new_tokens=60):
    """Greedy decoding, one prompt at a time (no padding, see load_model note)."""
    outs = []
    for p in prompts:
        enc = tok([p], return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                             repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        outs.append(tok.decode(gen[0, enc.input_ids.shape[1]:], skip_special_tokens=True))
    return outs


@torch.no_grad()
def next_token_logprobs(tok, model, prompts, batch_size=32):
    """log-softmax over the vocabulary for the token following each prompt. [N, V] float32 (cpu)."""
    batch_size = batch_limit(batch_size)
    outs = []
    for b in range(0, len(prompts), batch_size):
        enc = tok(prompts[b:b + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        states = model.model(**enc, use_cache=False, return_dict=True).last_hidden_state
        idx = (enc.attention_mask.sum(1) - 1).view(-1, 1, 1).expand(-1, 1, states.shape[-1])
        last = states.gather(1, idx)[:, 0, :]
        # Apply the same head and optional softcap as each supported causal LM,
        # only at the real final token. Avoid a full [B,T,V] logits allocation.
        logits = model.get_output_embeddings()(last)
        softcap = getattr(model.config, "final_logit_softcapping", None)
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        outs.append(torch.log_softmax(logits.float(), -1).cpu())
    return torch.cat(outs)


# ---------------------------------------------------------------- data / stats helpers
def load_acts(model_name, dataset):
    z = np.load(ACTS / slug(model_name) / f"{dataset}.npz")
    return {k: z[k] for k in z.files}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def cluster_boot_auc(y, s, groups, n_boot=1000, seed=0):
    """AUC with a cluster (group) bootstrap 95% CI."""
    from sklearn.metrics import roc_auc_score
    y, s, groups = np.asarray(y), np.asarray(s), np.asarray(groups)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return float(roc_auc_score(y, s)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    json.dump(obj, open(path, "w"), indent=1, default=default)
