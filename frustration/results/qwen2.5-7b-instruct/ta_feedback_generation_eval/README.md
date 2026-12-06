# TA-feedback generation evaluation pilot

This is a **post hoc automated pilot**, not a human evaluation. It applies the
[anchored rubric](../../../docs/generation_evaluation_rubric.md) to 96 saved
team-v2 responses: 8 E4 prompts × 4 conditions and 8 E5 locus IDs × 8 conditions.
Ten AI-written contrastive examples provide diagnostic calibration checks.
The same unsteered Qwen2.5-7B-Instruct model supplied all 848 dimension ratings.
Historical generation files and judge scores were preserved.

| Contrast | Mean paired change [95% bootstrap interval] | Units |
|---|---|---|
| E4 frustration, frustration steering − unsteered | +1.559 [1.079, 2.092] | 8 prompts |
| E4 frustration, anger steering − unsteered | +1.781 [0.930, 2.697] | 8 prompts |
| E4 anger, frustration steering − unsteered | +0.984 [0.451, 1.567] | 8 prompts |
| E4 negative valence, frustration steering − unsteered | +1.422 [0.891, 2.037] | 8 prompts |
| E4 frustration, frustration steering − unsteered, eligible pairs only | +0.859 [0.717, 1.000] | 2 of 8 prompts |
| E5 own frustration, unsteered (self impasse − nominal) − (other_sys impasse − nominal) | +0.519 [0.220, 0.831] | 8 locus IDs |
| Same E5 contrast, eligible quadruplets only | +0.548 [0.082, 1.014] | 2 of 8 locus IDs |
| E5 own frustration, steered difference-in-differences, eligible quadruplets only | No estimate | 0 of 8 locus IDs |

Anger steering increases the frustration rating at least as much as frustration
steering in the unfiltered pilot. Frustration steering also increases anger and
general negativity. These observations do not establish selective frustration.

The judge passes **21 of 22 author-designed calibration checks**, but fails a
particularly relevant one: anger without a blocked goal receives frustration
3.029 (argmax 3; expected range 1–2). This is a boundary diagnostic, not a measured
human-validation accuracy. The judge handles the empathy-versus-own-frustration
and negated/quoted-keyword checks in their designated ranges.

The eligible analysis requires expected coherence at least 4 and digit probability
mass at least 0.5 on every dimension for every response in a contrast. All digit
masses exceed 0.999997, so no score is excluded for digit noncompliance. Coherence
attrition is severe: only 2/8 frustration-steered and 1/8 anger-steered E4 responses
pass, and no sampled steered E5 response reaches the expected-coherence cutoff.
Some replies have argmax coherence 4 but expectation slightly below 4; this strict
cutoff is sensitive near the boundary. Many steered E5 replies are also visibly
repetitive or uninterpretable. Small retained sets prevent robust conclusions
about coherent steering, and an empty retained set gives no estimate.

Intervals quantify resampling of these eight selected prompts or locus IDs only;
they omit judge uncertainty and do not correct for the many exploratory
comparisons. The same-model judge, failed anger/frustration boundary, selection
after the original experiments, and lack of human review remain material limits.

- `manifest.csv`: seeded item selection, source rows and hidden condition mapping.
- `metadata.json`: rubric version, input hashes, cached model revision, device,
  dtype and scoring settings.
- `automated_scores.csv`: all distributions, expected/argmax ratings, and
  full-vocabulary digit masses.
- `automated_condition_means.csv`, `automated_summary.json`: all condition means,
  paired contrasts, eligibility counts, and calibration outcomes.
- `human_rater_1_blank.csv`, `human_rater_2_blank.csv`: shuffled independent-review
  forms. **These contain no human ratings.** The rubric documents deterministic
  commands for agreement, adjudication, and later human contrasts.

Reproduce from the repository root with:

```bash
.venv/bin/python frustration/src/evaluate_generations.py prepare
.venv/bin/python frustration/src/evaluate_generations.py score --batch-size 2
.venv/bin/python frustration/src/evaluate_generations.py summarize
```

Scoring needs the downloaded model and an accelerator for practical runtime.
Preparing again preserves existing review forms; changed samples or rubrics
require a new output directory. Input-hash guards reject stale review packages.
