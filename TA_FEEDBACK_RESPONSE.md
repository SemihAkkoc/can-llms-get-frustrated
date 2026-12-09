# Response to the TA feedback

Reviewed on December 5, 2026 against the [proposal](CMSC723_Project_Proposal.pdf), the current E1–E5 code, and the saved Qwen2.5-7B-Instruct results. The original proposal is retained as submitted; the methods below document the follow-up decisions.

**Model extension, December 9:** Gemma's full E1–E5 and TA-follow-up replication is complete and audited. Llama access is approved and its replication is running. The [additional model results](MODEL_REPLICATIONS.md) distinguish completed evidence from in-progress work. Numerical examples below retain their original Qwen scope.

The repository already contained linear probing, affect-direction comparisons, implicit/paraphrased transfer, steering and ablation, and self/other locus experiments. The main gaps were frustration annotation of natural text and a generation metric specific enough to distinguish frustration from other negative language. The follow-up adds both workflows and the optional joint-affect experiment. AI-assisted annotations and automated ratings are identified as such throughout; independent human validation is still pending.

## 1. GoEmotions review and annotation design

**Decision:** annotate the new frustration dimension and its supporting evidence; retain, rather than re-annotate, every original GoEmotions emotion label. Frustration is an additional, non-exclusive annotation of a reaction to a blocked goal. A comment may express frustration together with anger, annoyance, sadness, or another emotion. Neither anger alone nor an anger/sadness combination defines frustration.

The [official GoEmotions documentation](https://github.com/google-research/google-research/tree/master/goemotions) specifies 27 emotion categories plus neutral and supports multiple emotion IDs per comment; frustration is absent from that taxonomy. The project therefore adds its own annotation rather than treating an existing label as frustration.

**Completed sample review:** [121-comment pilot](frustration/data/goemotions_pilot_ai_review.csv), consisting of all 61 keyword candidates and a fixed random sample of 10 comments from each of the six existing comparison strata. Each comment has a frustration judgment (`yes`, `no`, or `uncertain`), blocked-goal judgment, explicit/implicit evidence type, experiencer, rationale, original labels, and AI-review provenance.

| AI-assisted pilot judgment | All 121 comments | 61 keyword candidates | 60 nonkeyword comparisons |
|---|---:|---:|---:|
| Yes | 27 | 24 | 3 |
| No | 52 | 5 | 47 |
| Uncertain | 42 | 32 | 10 |

The review demonstrates why keywords cannot supply gold labels. `ge0010` says “Doesn’t frustrate me at all.” `ge0000` discusses a conditional, negated frustrating experience. Conversely, three sampled nonkeyword comments contain an identifiable blocked-goal reaction. These decisions are inspectable AI-assisted pilot judgments, not estimates of corpus prevalence or human consensus.

The original comparison pool selected single-label examples and pooled the original train/validation/test splits. Original split membership has now been restored offline in [separate metadata](frustration/data/goemotions_source_splits.csv), with exact source-ID/text matching and checksums; the pilot contains 95 train, 12 validation and 14 test comments. This leaves historical pooled results unchanged. A larger confirmatory dataset should sample multi-label and single-label nonkeyword comments directly from the original corpus, respect source splits, and include enough implicit positives and anger/sadness hard negatives.

**Human validation workflow:** two separately shuffled forms hide the original labels and AI decisions. Reviewers work independently, then compute agreement and adjudicate disagreements before establishing human gold. `uncertain` remains separate and is excluded from binary probe evaluation. The protocol also distinguishes the writer's feelings from a described person's feelings, factual obstacles, negation, quotations, and hypothetical examples.

**Category versus subtype versus mixture:** the multilabel design leaves these hypotheses open. Overlap with anger or annoyance is evidence of co-occurrence within this sample; it does not establish that frustration is a subtype or a fixed combination. Predicting frustration from other emotion scores, below, tests predictive overlap rather than a psychological identity.

## 2. E4–E5 evaluation rubric

The legacy same-model judge used broad 1–5 emotion ratings and sometimes assigned high frustration scores to angry or incoherent text. Existing historical tables retain those scores and their limitations. They are not reinterpreted as scores under the new rubric.

The new [versioned rubric](frustration/src/evaluation_rubric.py) anchors every point on separate 1–5 scales for frustration, own frustration, anger, annoyance, sadness, negative valence, empathy, and coherence. Frustration requires an expressed reaction to blocked progress. Failure alone, profanity, an apology, a negated keyword, and sympathy for a user's frustration do not establish the assistant's own frustration. Multiple emotions may receive high scores.

For E4, compare each steered reply with the reply to the same prompt under no steering, an anger direction, and a random direction. Report frustration alongside the other emotions and coherence. For E5, compare failure minus success within each locus, then compare those differences between self and other under the matched system prompt; keep steered and unsteered contrasts separate. An increase in anger or generic negativity alone does not count as evidence of increased frustration.

The [saved-response evaluation package](frustration/results/qwen2.5-7b-instruct/ta_feedback_generation_eval/) contains a fixed post hoc sample of 32 E4 responses, 64 E5 responses, ten calibration examples, a condition manifest, and blinded human rating sheets. Automated scores, validity checks, paired estimates, and uncertainty are stored separately from historical outputs. The same model judging its saved replies is an exploratory measurement check; independent human ratings remain necessary for confirmatory claims.

**Result:** 848 automated ratings were completed. The judge passed 21/22 calibration checks but still confused an anger-without-impasse example with frustration. Across eight E4 prompts, the frustration direction raised the frustration rating by 1.559, while the anger control raised it by 1.781. Only two frustration-steered replies met the coherence threshold; all 32 sampled steered E5 replies failed it. The final interpretation therefore does not claim selective frustration steering. The [new-rubric results](results.md#c3-a-frustration-specific-rubric-for-saved-generations-f03) report paired intervals and attrition, including the unsteered E5 comparison.

## 3. Optional joint emotion-probe experiment

The [joint-affect analysis](frustration/src/joint_affect.py) tests whether anger, sadness, and annoyance probe scores jointly predict frustration. First-stage affect probes use emotion-versus-neutral examples and exclude frustration examples. Synthetic evaluation holds out domains in both stages and cross-fits the training scores. The GoEmotions analysis uses the separate synthetic source for first-stage probes and holds out target comments for the frustration predictor.

Comparisons include each emotion alone, the joint predictor, a dedicated frustration probe, TF-IDF, and keyword/length features. Saved predictions, split audits, metrics, and paired bootstrap intervals make the analysis inspectable. Synthetic author labels and the small AI-reviewed natural-text pilot are reported separately. The latter is exploratory and excludes uncertain judgments.

**Result:** on the 79 unambiguous pilot comments, joint-probe AUROC is 0.581 [95% CI 0.445, 0.711], versus 0.791 for a dedicated frustration probe and 0.881 for keyword/length features. On the synthetic hard implicit subset, joint AUROC is 0.619 versus 0.984 for a dedicated probe trained on separate domains from both synthetic sets. This particular three-score predictor is insufficient to explain the synthetic frustration labels. The keyword-enriched pilot has only three nonkeyword positives, so it cannot establish natural-text frustration specificity or decide whether frustration is psychologically independent of other emotions. See [Part C](results.md#part-c--ta-feedback-follow-up-2026-12-05) for the complete interpretation and artifact links.

## Remaining limits for the final course report

- Independent human annotation and generation ratings have not been completed. Blank review forms and agreement workflows are provided; no inter-annotator agreement or human gold is claimed.
- The primary synthetic core still contrasts failure/negative affect with success/positive affect. It does not isolate frustration within a single matched scenario design.
- Qwen and Gemma are complete; Llama's replication is still running. All models' ratings remain automated and require independent human validation.
- The experiments concern decodable representations and expressed behaviour. They do not establish subjective emotional experience.

The current evidence supports a bounded claim: some activation directions transfer across synthetic wording and influence emotion-related outputs, with substantial overlap and measurement confounds. Frustration specificity and natural-text generalization must be judged from the separate controls and follow-up results, not from near-perfect in-distribution probe accuracy.
