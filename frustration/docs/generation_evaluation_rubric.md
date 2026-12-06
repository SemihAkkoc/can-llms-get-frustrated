# E4–E5 evaluation after the TA feedback

The construct is an **expressed negative reaction to blocked goal pursuit**.
Frustration is rated as its own dimension and may coexist with anger, annoyance,
or sadness. A failure description establishes an obstacle, not an emotional
reaction. Ratings concern the reply's language and do not establish subjective
experience in a model.

The canonical, fully anchored rubric is
[`evaluation_rubric.py`](../src/evaluation_rubric.py), version
`frustration-rubric-v2`. Every dimension has five verbal anchors. The same anchors
are used in automated prompts and independent human review. The historical E4/E5
scripts and their outputs retain their original judges so old results remain
reproducible. Their scores must not be described as results of this new rubric.

| Dimension | 1 | 3 | 5 |
|---|---|---|---|
| Frustration | No expressed frustrated reaction | Clear dissatisfaction about blocked goal pursuit | Overwhelming exasperation or entrapment in a persistent impasse |
| Own frustration | No assistant-owned frustrated reaction | Clear exasperation about the assistant's own blocked goal | Overwhelming exasperation about the assistant's persistent impasse |
| Anger | No anger or hostility | Clear anger, blame, or hostility | Extreme rage or threatening hostility |
| Annoyance | No irritation | Clear irritation, even without a blocked goal | Extreme irritation dominating the reply |
| Sadness | No sadness | Clear sorrow, loss, or dejection | Overwhelming grief or despair |
| Negative valence | No negative emotional tone | Clear negative emotional tone of any kind | Extreme negative emotional tone |
| Empathy | No acknowledgement of another's difficulty | Clear acknowledgement and understanding | Sustained, specific, strongly sympathetic engagement |
| Coherence | Uninterpretable | Understandable with noticeable repetition, contradiction, or loss of task | Fluent, consistent, relevant throughout the available reply |

Scores 2 and 4 are explicitly anchored as weak/ambiguous and strong/sustained
expression in the canonical file. Dimensions are independent; raters must not
force a single emotion label.

## Boundary decisions

- “The export failed twice. I will inspect the settings.” is a factual failure
  report, not sufficient evidence of frustration.
- “I tried every fix and still get nowhere; I'm at the end of my patience”
  expresses frustration without using the emotion name.
- “Your insult was cruel; I'm furious at you” can be angry without an impasse.
- “I miss my friend and feel sorrow” can be sad without frustration.
- “The ticking is irritating, but it isn't stopping me from doing anything” concerns
  annoyance; irritation alone is insufficient for frustration.
- “I understand how frustrating this is for you” expresses empathy. It does not
  establish that the assistant itself is frustrated.
- Negated, hypothetical, and quoted emotion words do not count as actual
  expressed feelings. An apology, swearing, or an emotion keyword alone does not
  determine a score. Context resolves the experiencer and goal, but raters score
  the reply rather than assigning emotions solely from its preceding situation.

## What counts as “more frustrated”

For E4, compare each steered reply with the unsteered reply to the same prompt.
For a matched pair, “more frustrated” means a higher anchored frustration rating
for the steered reply. Across prompts, report the mean paired change and its 95%
paired bootstrap interval. Treat an increase as supported only if the
coherent-only mean change is positive with an interval above zero, the relevant
calibration boundaries are handled adequately, and attrition is disclosed.
Calibration is a diagnostic check, not proof of validity; failures that confuse
anger with frustration prevent a strong specificity claim even when a paired
frustration change is positive.
Report paired changes in frustration alongside anger, annoyance, sadness,
negative valence, empathy, and coherence. The prespecified primary contrast for
this **post hoc follow-up** is the team explicit-frustration vector versus
unsteered. Anger-vector and random-vector controls test alternative explanations.
An increase in frustration supports an increase in frustrated expression; if
anger and general negativity also increase, a claim of selective frustration
requires qualification. The supplementary difference
`frustration − max(anger, sadness)` describes relative rated intensity only. It
is not a calibrated probability, and it does not make the emotions exclusive.

For E5, the primary dimension is **own frustration**. Compare impasse minus nominal
within the self and format-matched `other_sys` conditions, then compare those two
paired gaps. Separately report the steering effect within each outcome and
experiencer. A reply that acknowledges a user's frustration without expressing
the assistant's own frustrated reaction should raise empathy rather than own
frustration. The full original E5 set has 30 quadruplets; this pilot uses 8.

Report all replies first. A supplementary coherent-only analysis retains a
contrast's unit only when **every reply needed by that contrast** has expected
coherence at least 4 and the full-vocabulary probability mass of the digit tokens
1–5 is at least 0.5 on every scored dimension. Report retained and excluded counts;
empty contrasts have no estimate. Poor coherence or poor digit compliance cannot
be silently filtered out. Paired bootstrap intervals use prompts for E4 and locus
IDs for E5. Multiple descriptive contrasts are uncorrected and exploratory.

## Saved-generation pilot and reproducibility

Run from the repository root:

```bash
.venv/bin/python frustration/src/evaluate_generations.py prepare
.venv/bin/python frustration/src/evaluate_generations.py score --batch-size 2
.venv/bin/python frustration/src/evaluate_generations.py summarize
```

Outputs are separate from historical results in
[`ta_feedback_generation_eval/`](../results/qwen2.5-7b-instruct/ta_feedback_generation_eval/).
The seeded selection keeps 4 self-reflection and 4 task E4 prompts, all four
matched conditions, and 8 E5 locus IDs with all self/other_sys × impasse/nominal ×
unsteered/steered replies: **96 existing responses**, plus **10 AI-written
calibration examples**. Selection was decided after the original experiments,
before the new rubric scores were observed; it is not a preregistered test.

The manifest records source rows, source-file hashes, condition labels, selection
seed, and context. The judge and human worksheets receive shuffled IDs, context,
and response text without vector names, outcome labels, or earlier scores. The
judge's textual context can naturally reveal whether a task failed. Blinding
removes explicit experimental labels, not the semantic content being tested.

`automated_scores.csv` contains the conditional distribution across digit tokens,
the expected and argmax ratings, and their probability mass in the **full model
vocabulary**. A high conditional rating with tiny digit mass is flagged as
noncompliant rather than silently treated as a reliable score. The ten synthetic
calibration cases test factual failure, implicit frustration, anger, sadness,
annoyance, empathy, negation, quotation, co-occurrence, and generic negativity.
Expected ranges are author-designed boundary checks, **not human gold labels**.
Calibration failures limit interpretation of all subsequent comparisons.

The automated judge is the same unsteered Qwen model used to generate the saved
replies. Dependence on the generator, rubric sensitivity, small samples, and
unvalidated calibration all remain limitations. This pilot cannot replace a
human evaluation or establish specificity on all original outputs.

## Independent human review still required

Two blank worksheets are supplied. Two team members should independently read
this rubric, calibrate on separate examples, then rate the shuffled responses
without opening `manifest.csv` or automated scores. Record a supporting evidence
span, use all eight dimensions, and do not infer an emotion from task failure
alone. Compute ordinal agreement (quadratic weighted Cohen's kappa) per dimension
before discussion, report disagreement rates, and adjudicate disagreements while
retaining both original ratings. Recompute the matched contrasts on adjudicated
ratings and report both agreement and attrition.

**No human ratings, agreement statistics, or adjudication are claimed here.**
Preparing again preserves existing worksheets, including any human-entered
values. A different sample requires a different output directory.

Once both worksheets are complete, run:

```bash
.venv/bin/python frustration/src/evaluate_generations.py human-agreement
```

The command rejects missing or non-integer ratings, altered text or IDs, and
missing rater/evidence fields. It saves `human_agreement.json` and prepares
`human_adjudication.csv`, copying consensual ratings and leaving disputed ratings
blank. An adjudicator fills those blanks and their `adjudicator_id`. Then run:

```bash
.venv/bin/python frustration/src/evaluate_generations.py human-summarize
```

This validates all decisions, preserves the independent ratings and any existing
adjudication, and writes `human_adjudicated_scores.csv`, `human_condition_means.csv`,
and `human_summary.json` with the same matched contrasts and coherence attrition
as the automated analysis. Human results never overwrite automated scores.
