"""CPU-only checks for complete continuation probabilities and softcapping."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import choice_scoring as S


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return {"short_prompt": [4], "long_prompt": [4, 5, 4], "multi": [1, 2, 6],
                "single": [3], "prefix": [1], "same": [3], "empty": []}[text]


class FakeModel:
    device = torch.device("cpu")

    def __init__(self, softcap=None):
        self.config = SimpleNamespace(final_logit_softcapping=softcap)
        self.lm_head = torch.nn.Identity()

    def model(self, input_ids, attention_mask, use_cache, return_dict):
        return SimpleNamespace(last_hidden_state=4 * torch.nn.functional.one_hot(input_ids, num_classes=8).float())


class ChoiceScoringTests(unittest.TestCase):
    def test_single_token_path_keeps_exact_next_token_scores(self):
        lp = torch.log_softmax(torch.arange(8).float()[None, :], -1)
        with patch.object(S.C, "next_token_logprobs", return_value=lp) as called:
            result = S.continuation_logprobs(Tokenizer(), FakeModel(), ["short_prompt"], ["single"])
        self.assertTrue(torch.equal(result, lp[:, [3]]))
        called.assert_called_once()

    def test_every_continuation_token_scored_with_right_padding_and_softcap(self):
        for softcap in (None, 2.0):
            logits = 4 * torch.nn.functional.one_hot(torch.tensor(4), 8).float()
            if softcap is not None:
                logits = torch.tanh(logits / softcap) * softcap
            first = torch.log_softmax(logits, -1).repeat(2, 1)
            with patch.object(S.C, "next_token_logprobs", return_value=first):
                result = S.continuation_logprobs(Tokenizer(), FakeModel(softcap), ["short_prompt", "long_prompt"], ["multi", "single"], batch_size=2)
            expected = first[:, [1, 3]].clone()
            for current, target in ((1, 2), (2, 6)):
                logits = 4 * torch.nn.functional.one_hot(torch.tensor(current), 8).float()
                if softcap is not None:
                    logits = torch.tanh(logits / softcap) * softcap
                expected[:, 0] += torch.log_softmax(logits, -1)[target]
            torch.testing.assert_close(result, expected)

    def test_duplicate_empty_and_prefix_overlapping_choices_rejected(self):
        for choices in (["single", "same"], ["empty"], ["prefix", "multi"]):
            with self.assertRaises(ValueError):
                S.continuation_tokens(Tokenizer(), choices)

    def test_option_normalization_stays_finite_at_tiny_absolute_mass(self):
        probabilities, mass = S.normalized_options([[-1000.0, -1001.0]])
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)
        self.assertGreater(probabilities[0, 0], probabilities[0, 1])
        self.assertEqual(float(mass[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
