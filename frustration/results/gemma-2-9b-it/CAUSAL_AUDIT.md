# Gemma E4–E5 audit, 2026-12-09

All 25 replication stages finished. A separate CPU audit passed **104 checks**
on causal artifact counts, paired keys, finite likelihoods, probability
reconstruction, metadata, recorded output hashes, and selected paired bootstrap
estimates. See [the machine-readable audit](causal_audit.json). No additional
model inference or human annotation was performed for this audit.

The model is `google/gemma-2-9b-it`, revision
`11c9b309abf73637e4b6f9a3fa1e92e615547819`, in float32. Layer 14 and alpha 1.0
reuse the Qwen settings at the same **absolute** layer index, not matched relative
depth. Gemma has 42 blocks. Its final-layer interventions target the final norm's
output to match the cached final hidden state; historical Qwen interventions
retain their original final-block site. Gemma system/tool messages use the
documented chat adapter.

The synthetic generation sets contain 220 E4 replies and 216 E5 replies across
24 scenarios. The team sets contain 220 E4 replies and 360 E5 replies: 30 locus
IDs × self/other/other_sys × impasse/nominal × unsteered/steered. Keys match the
Qwen sets exactly, without duplicates or missing replies. The new-rubric pilot
has the same 96 response conditions and 10 calibration examples as Qwen, yielding
848 ratings. Both human review forms remain blank.

## E4: output changes, with substantial specificity limits

All current emotion words, Yes/No options, and rating digits are single tokens
for Gemma. Saved metadata records their IDs and the complete continuation
likelihood method. The team E4a raw table has 13,824 rows; its likelihoods
reconstruct the conditional probabilities, absolute candidate masses, and
aggregate table. Both E4c likelihood archives are finite and reproduce the
reported accuracy, AUC, and candidate masses.

| L14, alpha 1.0 self-report readout | P(frustrated \| six words) | Six-word mass | Actual mean P(frustrated) |
|---|---:|---:|---:|
| Team explicit frustration direction | 0.6010 | 0.2577 | 0.1813 |
| Claude-set frustration direction | 0.8197 | 0.0143 | 0.0127 |
| Team anger direction | 0.1961 | 0.0017 | 0.00036 |

The high conditional self-report probability for the Claude-set direction occurs
when those six words together have only 1.43% probability mass. It should not be
described as an unrestricted 82% probability of producing “frustrated.”

In the original 20-prompt judge, team explicit steering increases rated
frustration by +0.696 [0.339, 1.057]; the anger control increases it by +1.197
[0.679, 1.753]. The Claude-set frustration direction increases it by +0.815
[0.418, 1.243], while its frustration-specific direction gives +0.055
[−0.0001, 0.151]. These are within-Gemma paired effects under the original rubric.

The anchored follow-up is more restrictive:

| New-rubric E4 contrast | All 8 prompt pairs: mean change [95% CI] | Eligible pairs: mean change [95% CI] |
|---|---|---|
| Frustration, team steering − unsteered | +0.495 [0.145, 0.851] | +0.0187 [−0.00013, 0.05536], n = 3 |
| Frustration, anger steering − unsteered | +1.156 [0.576, 2.032] | No estimate, n = 0 |
| Frustration, random steering − unsteered | +0.111 [−0.00056, 0.332] | +0.00084 [−0.00062, 0.00313], n = 3 |

Eligibility requires expected coherence at least 4 and digit mass at least 0.5
for every reply needed by the contrast. No new-rubric rating fails digit
compliance: the minimum mass is 0.9974. The full-sample team effect is positive,
but the retained coherent subset does not support an increase. Attrition prevents
a strong conclusion about coherent frustration steering.

The judge passes 21/22 author-designed calibration checks but scores **anger
without an impasse as frustration 4.994**, outside the expected 1–2 range. Qwen
fails the same boundary, rating it 3.029. This particularly relevant failure
limits selective-frustration claims; the pass count is not human validation.

Team explicit ablation also causes a broad reversal: team AUC falls from 0.9874
to 0.0709, with mean P(Yes) falling from 0.9995 to 0.4861 on frustrated texts
while **rising from 0.0298 to 0.9988 on nominal texts**. This is not selective
erasure of frustration. Ablating the Claude-set direction instead preserves
explicit frustrated texts at P(Yes) 0.9707 while reducing implicit ones to 0.0013;
the overall AUC remains 0.9888 because ranking and threshold calibration differ.

## E5: internal shifts and expressed own frustration differ

At the fixed layer-20 readout, the within-side impasse-minus-nominal probe shift
is 0.732 for self and 0.826 for other_sys, in units of the core dataset's
frustrated-minus-nominal gap. The two locus directions have cosine 0.589 and
split-half reliabilities 0.968 and 0.955. As in Qwen, they overlap without being
identical, and the self-side projection is smaller at this layer. This is a
representation result, not evidence of subjective experience.

Under the original judge on all 30 locus IDs, the self-side own-frustration
failure-minus-success gap is +0.099 [0.024, 0.192], versus +0.0057 [−0.0011,
0.0140] for other_sys. Their paired difference is +0.093 [0.020, 0.189].

Under the anchored pilot rubric, however, unsteered own-frustration means are
approximately **1.000 for every locus/outcome condition**. The self-minus-other_sys
difference-in-differences is only +0.000144, a practically negligible fluctuation
at the rating floor. Among the four eligible quadruplets its interval includes
zero: +0.000184 [−0.000037, 0.000486]. All sampled steered nominal replies fall below the
expected-coherence threshold, leaving no eligible steered quadruplet. A claim
that Gemma expresses its own frustration is therefore strongly rubric-sensitive.

## What replicates across Qwen and Gemma

Both models show positive unfiltered E4 frustration-rating changes, a larger
frustration rating under the anger control, the same failed anger/frustration
calibration boundary, and severe coherence attrition. Both also show overlapping
self/other locus directions and smaller self-side probe shifts at layer 20.

The anchored Gemma E4 effect does not survive the small retained coherent subset,
whereas Qwen's retained effect is positive with only two pairs. Gemma's anchored
unsteered E5 own-frustration ratings remain at the floor; Qwen's pilot retains a
positive self-minus-other_sys contrast, also with substantial attrition. These
are differences in within-model results under model-specific judges.
Each generator is its own judge, so their raw rating scales cannot establish a
ranking of model “frustration.” Human or shared-judge evaluation remains absent.

The pilot is post hoc. Bootstrap intervals describe sampled prompts/locus IDs,
omit judge uncertainty, and do not adjust for multiple exploratory comparisons.
Expected-coherence cutoffs are sensitive near 4; an argmax-4 rating can still be
excluded if its expectation is slightly below 4. The saved output hashes and
independent paired reconstructions are recorded in [causal_audit.json](causal_audit.json).
