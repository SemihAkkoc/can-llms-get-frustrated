"""CPU-only compatibility checks using tiny random models; no pretrained downloads."""
import copy
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import (BatchEncoding, Gemma2Config, Gemma2ForCausalLM,
                          LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common as C


class TokenizerStub:
    def __call__(self, prompts, **kwargs):
        tokens = [[2 + ord(c) % 60 for c in prompt] for prompt in prompts]
        size = max(map(len, tokens))
        return BatchEncoding({
            "input_ids": torch.tensor([row + [0] * (size - len(row)) for row in tokens]),
            "attention_mask": torch.tensor([[1] * len(row) + [0] * (size - len(row)) for row in tokens]),
        })


class ChatStub:
    def __init__(self, name):
        self.name_or_path = name

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        return str(messages)


def models():
    common = dict(vocab_size=64, hidden_size=16, intermediate_size=32,
                  num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                  max_position_embeddings=128, pad_token_id=0, bos_token_id=1, eos_token_id=1)
    for cls, config in (
        (Qwen2ForCausalLM, Qwen2Config(**common)),
        (LlamaForCausalLM, LlamaConfig(**common)),
        (Gemma2ForCausalLM, Gemma2Config(**common, head_dim=8, sliding_window=16,
                                       final_logit_softcapping=30.0)),
    ):
        config._attn_implementation = "eager"
        yield cls(config).to("cpu").eval()


class CompatibilityTests(unittest.TestCase):
    def test_rendered_span_prefers_exact_source_and_tolerates_template_trim(self):
        text = "  a message \n"
        exact = "prefix" + text + "suffix"
        start, end = C.rendered_text_span(exact, text)
        self.assertEqual(exact[start:end], text)
        trimmed = "prefix" + text.strip() + "suffix"
        start, end = C.rendered_text_span(trimmed, text)
        self.assertEqual(trimmed[start:end], "a message")
        with self.assertRaisesRegex(ValueError, "only whitespace"):
            C.rendered_text_span("prefix", " \n")
        with self.assertRaisesRegex(ValueError, "absent from rendered"):
            C.rendered_text_span("prefix", "different content")

    def test_loader_pins_same_requested_revision_for_tokenizer_and_model(self):
        tok = SimpleNamespace(pad_token=None, eos_token="eos")
        model = torch.nn.Linear(2, 2)
        with patch.dict(os.environ, {"FRUSTRATION_MODEL_REVISION": "test-commit"}), \
             patch("transformers.AutoTokenizer.from_pretrained", return_value=tok) as tok_load, \
             patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model) as model_load, \
             patch.object(C, "device", return_value="cpu"):
            loaded_tok, loaded_model = C.load_model("test/model")
        self.assertIs(loaded_tok, tok)
        self.assertIs(loaded_model, model)
        self.assertEqual(tok_load.call_args.kwargs["revision"], "test-commit")
        self.assertEqual(model_load.call_args.kwargs["revision"], "test-commit")
        self.assertEqual(tok.padding_side, "right")
        self.assertEqual(tok.pad_token, "eos")
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_gemma_adapter_keeps_system_and_tool_text_without_mutating_input(self):
        original = [{"role": "system", "content": "Solve this."},
                    {"role": "assistant", "content": "Call the tool."},
                    {"role": "tool", "content": "FAILED"},
                    {"role": "user", "content": "Try again."}]
        saved = copy.deepcopy(original)
        tok = ChatStub("google/gemma-2-9b-it")
        C.chat(tok, original)
        self.assertEqual(original, saved)
        self.assertEqual([m["role"] for m in tok.messages], ["user", "assistant", "user"])
        self.assertEqual(tok.messages[0]["content"], "System instruction:\nSolve this.")
        self.assertEqual(tok.messages[-1]["content"], "Tool output:\nFAILED\n\nTry again.")
        self.assertTrue(tok.kwargs["add_generation_prompt"])

    def test_qwen_and_llama_native_chat_unchanged(self):
        for name in ("Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"):
            tok = ChatStub(name)
            messages = [{"role": "user", "content": "Hello"}, {"role": "tool", "content": "OK"}]
            C.chat(tok, messages, system="Be helpful")
            self.assertEqual(tok.messages, [{"role": "system", "content": "Be helpful"}] + messages)

    def test_batch_limit_is_optional_and_never_increases_explicit_batch(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(C.batch_limit(32), 32)
        with patch.dict(os.environ, {"FRUSTRATION_BATCH_SIZE": "2"}):
            self.assertEqual(C.batch_limit(32), 2)
            self.assertEqual(C.batch_limit(1), 1)
        with patch.dict(os.environ, {"FRUSTRATION_BATCH_SIZE": "0"}):
            with self.assertRaises(ValueError):
                C.batch_limit(32)

    @torch.no_grad()
    def test_backbone_hidden_states_and_last_token_logprobs_match_native_forward(self):
        torch.manual_seed(723)
        tok, prompts = TokenizerStub(), ["abc", "longer"]
        enc = tok(prompts)
        for model in models():
            with self.subTest(model=model.config.model_type):
                native = model(**enc, output_hidden_states=True, use_cache=False)
                positions = enc.attention_mask.sum(1) - 1
                expected_logits = native.logits[torch.arange(len(prompts)), positions].float()
                expected = torch.log_softmax(expected_logits, -1)
                actual = C.next_token_logprobs(tok, model, prompts, batch_size=2)
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
                last, _ = C.hidden_states(tok, model, prompts, batch_size=2)
                expected_states = torch.stack(native.hidden_states, 1)
                expected_last = expected_states[torch.arange(len(prompts)), :, positions].numpy()
                np.testing.assert_allclose(last, expected_last, rtol=1e-6, atol=1e-6)

    @torch.no_grad()
    def test_final_intervention_matches_recorded_space_for_new_families(self):
        enc = TokenizerStub()(["abc"])
        for model in models():
            n = model.config.num_hidden_layers
            with self.subTest(model=model.config.model_type):
                if model.config.model_type == "qwen2":
                    self.assertIs(C.intervention_module(model, n), model.model.layers[-1])
                    self.assertIn("legacy", C.compatibility_metadata(model)["final_layer_intervention"])
                    continue
                self.assertIs(C.intervention_module(model, n), model.model.norm)
                baseline = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[-1]
                direction = np.zeros(model.config.hidden_size, dtype=np.float32)
                direction[0] = 1
                with C.steer(model, n, direction, 0.5):
                    steered = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[-1]
                expected = baseline.clone()
                expected[..., 0] += 0.5
                torch.testing.assert_close(steered, expected)
                with C.ablate(model, {n: direction}):
                    ablated = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[-1]
                torch.testing.assert_close(ablated[..., 0], torch.zeros_like(ablated[..., 0]), atol=1e-6, rtol=0)
                restored = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[-1]
                torch.testing.assert_close(restored, baseline)


if __name__ == "__main__":
    unittest.main()
