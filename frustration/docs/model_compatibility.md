# Model compatibility for the additional experiments

The shared pipeline supports the Qwen2.5, Llama 3.1 and Gemma 2 architectures.
The following details matter when comparing new runs with the historical Qwen
results. Each new team-cache run records them in its configuration.

## Conversation formatting

Qwen and Llama use their native tokenizer chat templates unchanged. Gemma 2's
[official instruction tokenizer template](https://huggingface.co/google/gemma-2-9b-it/blob/main/tokenizer_config.json)
rejects a system role and requires alternating user/assistant messages. The Gemma
adapter therefore presents the system instruction as an initial user turn prefixed
`System instruction:`, and tool observations as user turns prefixed `Tool output:`.
Assistant tool-call narration remains an assistant turn. Adjacent turns with the
same role are combined with a blank line; no original message text is dropped.
The adapter creates new message objects and does not alter stored stimuli.

This presents scripted observations to Gemma; it is not native tool execution.
The same adapter is used for both cached locus states and generation. System and
tool formatting is consequently an additional caveat for comparisons across
model families, while impasse/success comparisons within a family share the format.

The actual cached Gemma tokenizer rendered all 180 updated team locus prompts
successfully. The original Qwen/Llama rendering path is unchanged.

## Hidden states and interventions

The pipeline retains Hugging Face's hidden-state tuple convention: index 0 is
the embedding state, intermediate entries are decoder block outputs, and the
final entry is after the model's final normalization. Gemma's initial embedding
state includes its embedding scaling. The installed Transformers 4.57.6
[Gemma source](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma2/modeling_gemma2.py)
and [Llama source](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py)
apply final normalization after the decoder blocks.

For new Llama and Gemma runs, a final-layer steering or ablation direction is
applied at the final normalization's output, matching the representation from
which it was learned. Intermediate interventions remain at decoder block outputs.
Historical Qwen reproduction retains its original final-block intervention,
although Qwen's final cached state is post-normalization. That legacy final-layer
space mismatch is recorded explicitly. The headline interventions at layer 14,
and the intermediate-layer probe comparisons, do not involve the final-layer
exception.

## Memory and reproducibility

Activation extraction calls the model backbone directly, producing the same hidden
states without allocating vocabulary logits at every token. Next-token scoring
applies the native output head only to the last real token of each right-padded
prompt. Gemma's configured final-logit softcap is applied before log-softmax,
matching its native causal-LM forward pass.

`FRUSTRATION_BATCH_SIZE=2` caps readout and next-token batches for large-model runs;
an explicit smaller batch remains smaller. With the variable absent, historical
batch defaults are unchanged. `team_cache.py --batch 2` also sets the cache batch.
`FRUSTRATION_MODEL_REVISION` pins both tokenizer and weights to the same requested
revision. The experiment runner records the actual revision and model settings.

Focused tests instantiate tiny random Qwen2, Llama and Gemma2 models **on CPU**, with
no pretrained-model download. They verify that backbone states and optimized
next-token log probabilities match native model forward passes within `1e-6`,
including Gemma's softcap. They also check final-normalization intervention sites,
hook removal, message preservation, batch caps and revision pinning. These tests
check implementation compatibility; completed full-model experiments are recorded
separately in the run tracker and model-specific results.

```bash
HF_HUB_OFFLINE=1 PYTHONPYCACHEPREFIX=/tmp/frustration-pycache \
  .venv/bin/python -m unittest discover -s frustration/tests \
  -p 'test_model_compatibility.py' -v
```
