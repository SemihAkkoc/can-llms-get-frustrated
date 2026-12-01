"""Shared helpers: model loading, activation extraction, steering/ablation hooks, probe utilities."""
import json, contextlib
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
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "right"   # NOTE: left padding yields NaNs on MPS (any dtype); right padding verified identical to unpadded
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, low_cpu_mem_usage=True).to(device()).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def layers_of(model):
    return model.model.layers  # Qwen2 / Llama / Gemma all expose model.model.layers


def bos_text(tok):
    """A sequence-start token for raw-text inputs (absorbs the first-position attention-sink artefact)."""
    return tok.bos_token or tok.eos_token or ""


def chat(tok, messages, add_generation_prompt=True, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)


@torch.no_grad()
def hidden_states(tok, model, prompts, batch_size=32, pool_from=None):
    """Residual stream at every layer (index 0 = embeddings, l = output of block l).
    Returns last[N, L+1, d] (final real token) and mean[N, L+1, d] (mean over tokens >= pool_from[i], default: skip 1st token)."""
    last, mean = [], []
    for b in range(0, len(prompts), batch_size):
        chunk = prompts[b:b + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)   # right padded
        out = model(**enc, output_hidden_states=True)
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
    out = {"chat_last": [], "text_mean": [], "text_last": []}
    n_massive = 0
    for b in range(0, len(texts), batch_size):
        chunk = texts[b:b + batch_size]
        prompts = [chat(tok, [{"role": "user", "content": t}], system=system) for t in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        enc = enc.to(model.device)
        hs = torch.stack(model(**enc, output_hidden_states=True).hidden_states, dim=1).float()     # [B, L+1, T, d]
        B, NL, T, D = hs.shape
        span = torch.zeros(B, T)
        last_text = torch.zeros(B, dtype=torch.long)
        for i, (t, p) in enumerate(zip(chunk, prompts)):
            s0 = p.rindex(t)
            s1 = s0 + len(t)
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
    """Add coeff * vec to the residual stream at the OUTPUT of block `layer` (1-indexed like hidden_states), all positions."""
    if coeff == 0 or vec is None:
        yield
        return
    v = (coeff * torch.as_tensor(vec)).to(model.device, dtype=next(model.parameters()).dtype)

    def hook(mod, inp, out):
        if isinstance(out, tuple):
            return (out[0] + v,) + tuple(out[1:])
        return out + v
    h = layers_of(model)[layer - 1].register_forward_hook(hook)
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
        hooks.append(block.register_forward_hook(hook))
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
    outs = []
    for b in range(0, len(prompts), batch_size):
        enc = tok(prompts[b:b + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**enc).logits.float()                           # [B, T, V], right padded
        idx = (enc.attention_mask.sum(1) - 1).view(-1, 1, 1).expand(-1, 1, logits.shape[-1])
        outs.append(torch.log_softmax(logits.gather(1, idx)[:, 0, :], -1).cpu())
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
