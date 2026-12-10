# Additional model experiments

Verified on December 10, 2026: **both new models completed all 25 stages**. Gemma-2-9b-it finished on December 7 and Llama-3.1-8B-Instruct on December 9. Final checks cover saved artifacts, numerical results, and the comparison export. The earlier access-denied and interrupted attempts remain in the tracker as history. Independent human annotation and generation ratings are still pending.

## Models and protocol

| Model | Revision | Architecture | Current status |
|---|---|---|---|
| Qwen2.5-7B-Instruct | Historical run; see existing results | 28 blocks, hidden size 3,584 | Original experiments and TA follow-up retained |
| Gemma-2-9b-it | `11c9b309abf73637e4b6f9a3fa1e92e615547819` | 42 blocks, hidden size 3,584 | All 25 stages complete, float32 on MPS |
| Llama-3.1-8B-Instruct | `0e9e39f249a16976918f6564b8830bc894c89659` | 32 blocks, hidden size 4,096 | All 25 stages complete, float32 on MPS |

The replication uses the existing frozen synthetic, GoEmotions, and extended team datasets. It runs E1–E5 on the synthetic set and team v2, the joint-affect prediction experiment, and the same seeded eight-prompt/eight-locus rubric pilot used for Qwen. Source labels and the AI-assisted frustration annotations are unchanged. Independent human annotation and generation ratings remain pending.

The original absolute steering/readout settings, including layer 14 and alpha 1.0, are inherited from Qwen. Layer 14 represents different relative depths in these architectures; it is not a newly selected best layer for Gemma. The full per-layer analyses provide the depth context.

## Three-model comparison

| Representation test | Qwen | Gemma | Llama | TF-IDF |
|---|---:|---:|---:|---:|
| Synthetic hard-set CV, L14 | 0.9980 | 0.9963 | 0.9997 | 0.9950 |
| Templated → hard, L14 | 0.7496 | 0.7301 | 0.8312 | 0.5185 |
| Templated → hard, L24 | 0.9136 | 0.9324 | 0.8808 | 0.5185 |
| Team explicit → paraphrased, L14 | 0.9896 | 0.9946 | 0.9926 | 0.7753 |
| Team → independent hard set, L14 | 0.7527 | 0.7660 | 0.8764 | 0.2975 |
| Synthetic → team evaluation, L14 | 0.9883 | 0.9897 | 0.9881 | 0.6391 |

Values are AUROC with `chat_last` readouts. All three models reproduce transfer beyond TF-IDF word overlap. The small Llama in-distribution gain over TF-IDF is +0.00472 [95% paired bootstrap CI 0.00055, 0.01074]; it should not be described as an exact tie. The high lexical baseline and synthetic design still limit what this gain establishes. Cross-model differences are descriptive because fixed absolute layers differ in relative depth.

The [comparison CSV](frustration/results/comparison/model_comparison.csv) and [JSON](frustration/results/comparison/model_comparison.json) provide exact source locations, hashes, confidence intervals, evaluation types, and retained/excluded counts. There are 63 records: 59 numeric estimates and four empty eligible subsets, with **no pending or invalid sources**. An empty subset is a documented lack of an estimate, not an unfinished experiment. Regenerate with `.venv/bin/python frustration/src/compare_models.py`.

## Completed Llama analyses

Llama's fixed-L14 synthetic hard-set AUROC is 0.99972 [0.99889, 1.00000], and templated-to-hard transfer is 0.83120 [0.79009, 0.87158]. Team-to-independent-hard transfer is 0.87639 [0.83527, 0.91658]. Natural-text keyword-proxy AUROC remains weak: 0.523 for the team-trained probe and 0.588 for the synthetic-trained probe. These keyword proxies are distinct from frustration annotations.

On the 79 AI-reviewed natural comments, target-comment CV gives joint-affect AUROC 0.642 [0.503, 0.765], dedicated-frustration AUROC 0.745 [0.633, 0.847], and keyword/length 0.881 [0.781, 0.967]. This is supervised target CV, not zero-shot transfer, and the pilot remains keyword-enriched and unvalidated by humans.

The anchored E4 pilot shows a team-steering frustration-rating increase of +0.957 [0.448, 1.474] across eight prompts. Among five eligible coherent pairs it is +0.438 [0.055, 0.821], while anger also increases by +0.516 [0.193, 0.839] in that subset. Anger steering raises the full-sample frustration score more strongly, +2.170 [1.621, 2.646], but has no eligible coherent pair. These effects do not establish selective frustration. The judge passes 20/22 author-designed checks and fails both anger-without-impasse and generic-negativity frustration boundaries.

For anchored E5 own frustration, the unsteered self-minus-other difference-in-differences is +0.193 [−0.091, 0.508] across eight locus IDs and +0.217 [−0.161, 0.601] across six eligible quadruplets. Neither interval excludes zero. At L20, the self/other direction cosine is 0.355 and their core-gap-scaled probe shifts are 0.321/1.036; internal encoding and expressed own frustration remain different measurements.

Team explicit-direction ablation broadly disrupts recognition: AUROC 0.9790 → 0.1982, with mean P(Yes) on nominal texts rising from 0.1241 to 0.7142. It cannot be interpreted as selective erasure. The complete [Llama run state](frustration/runs/replications/llama-3.1-8b-instruct.json) and [completion audit](frustration/results/llama-3.1-8b-instruct/completion_audit_2026-12-10.json) verify 72 output hashes, 128 input hashes, 90 source references, all five caches, generation pairing, and 208 independently reconstructed anchored point/CI/count estimates. The 848 automated ratings are complete; human rating sheets remain blank.

## Completed Gemma analyses

Gemma's full pipeline is complete. The tables below emphasize fixed-layer comparisons and the controls that limit interpretation. Qwen's historical results remain unchanged.

| Analysis | Gemma result | Interpretation |
|---|---|---|
| Synthetic E1, hard implicit set, fixed `chat_last` L14 | AUROC 0.9963 [0.9915, 0.9996]; TF-IDF 0.995 [0.989, 0.999] | No clear in-distribution advantage over wording |
| Synthetic E2, L14 raw frustration-direction cosine | Anger 0.782, annoyance 0.791, sadness 0.756 | Substantial overlap with other negative emotions |
| Synthetic E2, L14 direction reliability and overlap | Split-half reliability 0.970; other-negative directions explain 77.1% of the frustration vector | A reliable direction need not be emotion-specific |
| Synthetic E2, L24 frustration-specific direction | AUROC 0.953; orthogonalized direction 0.954 | A narrower synthetic contrast remains decodable; it does not establish independent psychological categories |
| Synthetic E3, templated-to-hard transfer at fixed L14 | AUROC 0.730; TF-IDF 0.519 | Better transfer across synthetic designs than word overlap alone |
| E3, keyword-selected GoEmotions frustration vs other negative comments at L14 | AUROC 0.675; TF-IDF 0.832 | The historical keyword test does not establish natural-text frustration specificity |

Intervals resample scenario domains over fixed held-out predictions. The best E1 layer, 20, was selected after observing the new results and reaches AUROC 0.9999; the fixed-layer estimate is the comparison carried forward here. The [E1 summary](frustration/results/gemma-2-9b-it/e1_summary.json), [E2 table](frustration/results/gemma-2-9b-it/e2_layer_table.csv), and [run state](frustration/runs/replications/gemma-2-9b-it.json) retain the full outputs and verification records.

### Team data and annotation pilot

| Fixed `chat_last` L14 test | Gemma AUROC [95% CI] | Qwen AUROC [95% CI] | TF-IDF |
|---|---|---|---:|
| Team explicit → paraphrased | 0.9946 [0.9896, 0.9985] | 0.9896 [0.9762, 0.9992] | 0.7753 |
| Team → independent synthetic hard set | 0.7660 [0.7030, 0.8305] | 0.7527 [0.7102, 0.7921] | 0.2975 |
| Independent synthetic → team evaluation | 0.9897 [0.9731, 1.0000] | 0.9883 [0.9744, 0.9973] | 0.6391 |

Both models transfer across wording and independently authored synthetic datasets better than word overlap alone. The team-trained natural-text keyword proxy remains near chance: AUROC 0.505 for Gemma and 0.520 for Qwen. These are descriptive cross-model comparisons; equal absolute layers do not match relative depth.

On the 79 unambiguous AI-reviewed GoEmotions comments, the joint anger/sadness/annoyance predictor reaches AUROC 0.654 [0.510, 0.776], versus 0.833 [0.719, 0.932] for a dedicated Gemma frustration probe and 0.881 [0.781, 0.967] for keyword/length features. These are **target-comment cross-validation results**, not synthetic-trained zero-shot frustration detection. Only the joint predictor's first-stage affect probes use the independent synthetic source. The enriched, AI-labelled pilot and three nonkeyword positives cannot establish natural-text frustration specificity.

### Steering, ablation, and locus

The same-model judge passes 21/22 author-designed calibration checks but rates anger without an impasse as frustration 4.994, outside the intended 1–2 range. The pass count is not human validation. Under the anchored eight-prompt pilot:

| Gemma E4 frustration-rating contrast | All pairs, mean change [95% CI] | Coherent eligible pairs |
|---|---|---|
| Team frustration steering − unsteered | +0.495 [0.145, 0.851], n=8 | +0.0187 [−0.00013, 0.05536], n=3 |
| Anger steering − unsteered | +1.156 [0.576, 2.032], n=8 | No estimate, n=0 |

The retained coherent subset does not support an increase in frustration. All-sample increases, a stronger anger control, and the failed calibration boundary do not establish selective frustration steering. Coherence eligibility requires every reply in a contrast to have expected coherence ≥4 and digit mass ≥0.5; attrition and threshold sensitivity must accompany the estimates.

Self-report readouts also require their absolute probability mass: the synthetic frustration direction gives P(frustrated | six words)=0.820, but those words jointly have mass 0.0143 and actual mean P(frustrated) is 0.0127. The team explicit direction gives 0.601 conditional, mass 0.258, and actual mean P(frustrated)=0.181. Conditional probabilities are not unrestricted self-reports.

Team explicit-direction ablation broadly reverses the recognition task: AUROC falls from 0.9874 to 0.0709, and mean P(Yes) on nominal texts rises from 0.0298 to 0.9988. This cannot be described as selective removal of frustration.

At layer 20, self and format-matched other failure-minus-success directions have cosine 0.589; their core-gap-scaled probe shifts are 0.732 and 0.826. The original 30-pair judge gives a self-minus-other own-frustration difference of +0.093 [0.020, 0.189]. Under the stricter pilot rubric, however, unsteered own-frustration scores remain near 1.000 in all conditions; the eligible four-quadruplet difference is +0.000184 [−0.000037, 0.000486]. Expressed own frustration is therefore rubric-sensitive and not a robust Gemma finding.

See the [causal audit](frustration/results/gemma-2-9b-it/CAUSAL_AUDIT.md), [representation audit](frustration/results/gemma-2-9b-it/representation_audit.json), and [supplemental provenance audit](frustration/results/gemma-2-9b-it/provenance_audit_2026-12-09.json). The provenance audit verifies 67 originally recorded outputs, all 128 recorded inputs, and all 72 outputs required by the final runner, including five likelihood artifacts added to its declarations after the controller started. Gemma's original headline implementation matches commit `bcc8299`; its later optimization passed exact-equivalence tests and was not substituted into the completed results.

## Compatibility and validation

Gemma's native chat template rejects system and tool roles. Its adapter places system instructions in an initial user turn and labels tool observations in user turns while retaining their text. This is a scripted conversation format, not native tool execution. Qwen and Llama retain their native templates. See [model compatibility](frustration/docs/model_compatibility.md).

Hidden states follow the Hugging Face convention: intermediate block outputs and a final state after final normalization. New Llama/Gemma final-layer interventions are applied after that normalization so the vector and intervention site match. Qwen's historical final-block intervention remains available for reproducing the old results; this difference matters for cross-model ablation comparisons.

Option scores use complete continuation likelihoods, with token IDs and candidate probability mass recorded. Existing Gemma and Qwen options are single tokens, but the implementation no longer silently truncates a multi-token option. Ratings conditional on a supplied option set are not unrestricted emotion probabilities.

The model judge is the generator itself, unsteered. Judge means across models are not a calibrated ranking of emotional expression. Interpret within-model paired changes together with candidate mass, calibration, and coherence attrition. Neither decodability nor steering establishes subjective experience.

Gemma's numerical preflight checks finite readouts, single-versus-batched consistency, all 180 locus templates, and final-layer interventions. Its token-parity audit is stored with the preflight. A tokenizer-only regression audit also verified all 3,641 text spans on both Gemma and Qwen. Gemma trims boundary whitespace in 128 Reddit comments; the readout code now locates the rendered content without modifying the stored source text. Qwen's exact source spans are unchanged.

## Reproduction and run records

The [runner documentation](frustration/docs/replication_runner.md) describes all 25 stages, checkpoints, source/input/output hashes, and bounded CPU workers. Weights and activation caches are not committed. Model weights are read from the local Hugging Face cache; no credential values are recorded in project outputs.

Run from the repository root after downloading the approved model:

```bash
.venv/bin/python frustration/src/run_replications.py \
  --models google/gemma-2-9b-it \
  --revision 11c9b309abf73637e4b6f9a3fa1e92e615547819 \
  --offline --batch 8 --jobs 8

.venv/bin/python frustration/src/run_replications.py \
  --models meta-llama/Llama-3.1-8B-Instruct \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659 \
  --offline --batch 8 --jobs 8
```

The same command resumes completed stages only after checking their hashes. An explicit subset of stages is recorded as partial. The [Gemma run state](frustration/runs/replications/gemma-2-9b-it.json), [Llama run state](frustration/runs/replications/llama-3.1-8b-instruct.json), and [experiment tracker](experiment_tracker.md) retain the completed runs and earlier failed or blocked attempts.
