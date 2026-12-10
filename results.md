# Can LLMs Get Frustrated? — Experiment results (E1–E5)

**Runs:** 2026-11-16 (dataset written by Claude) · 2026-11-17 (team dataset, `Data/`) · 2026-12-01 (extended team dataset, `Data-updated/`) · 2026-12-05 (TA follow-up pilots) · 2026-12-07 (Gemma replication) · 2026-12-09 (Llama replication) · **Completion verified:** 2026-12-10 · **Completed models:** Qwen2.5-7B-Instruct, Gemma-2-9b-it, Llama-3.1-8B-Instruct · **Run log:** [experiment_tracker.md](experiment_tracker.md) · **Code:** [frustration/src/](frustration/src/)

This file reports what was run and what came out. Interpretation for the report is left to the team; "Things to read carefully" and "Open questions" near the end list what needs a human decision.

> **Additional models, verified 2026-12-10.** Gemma and Llama both completed all 25 replication stages. [Part D](#part-d--gemma-replication-completed-2026-12-07-audited-2026-12-09) and [Part E](#part-e--llama-replication-completed-2026-12-09-verified-2026-12-10) summarize their results; Parts A–C retain the original Qwen numbers. See [MODEL_REPLICATIONS.md](MODEL_REPLICATIONS.md) and the [source-linked comparison table](frustration/results/comparison/model_comparison.csv) for the three-model evidence.

> **TA follow-up, 2026-12-05.** [Part C](#part-c--ta-feedback-follow-up-2026-12-05) adds an explicitly AI-reviewed GoEmotions pilot, the optional joint anger/sadness/annoyance predictor, and a separate E4/E5 rubric evaluation. Parts A and B retain the historical keyword-based GoEmotions experiment and legacy judge ratings. Neither is a human-validated frustration benchmark. The [response to the TA](TA_FEEDBACK_RESPONSE.md) maps each comment to the changes and remaining validation.

> **Update, 2026-12-01.** Everything was re-run on the extended team dataset in `Data-updated/` (runs U01–U10).
> - **Unchanged.** The core scenarios file is identical to the first version. Every E1 and E3 number, and every result for the team-derived and Claude-set vectors, reproduced exactly.
> - **Changed.** E2 and the E4 control vectors now use 64 affect-control pairs instead of 16. E5 now uses 30 locus quadruplets that include *success* versions of each prompt, which allows format-matched comparisons. A GoEmotions out-of-distribution test was also added.
> - **Correction.** The first version said the team's anger and negative-valence control vectors also steer the model's self-report to "frustrated". That did not hold up (see A4), and the claim is withdrawn.
>
> Part A reports the updated data and shows the first version's numbers where they differ. Part B, the Claude-written dataset, is unchanged.

## Read this first

1. **There are two datasets, with different designs.**
   - *Team dataset* (Part A): 100 technical-task scenarios, each ending either frustrated (goal blocked) or nominal (goal achieved), in explicit, implicit and paraphrased wording. It also has 64 affect-control pairs and 30 locus quadruplets (the model's own vs a user's task, each failing or succeeding).
   - *Claude-written dataset* (Part B): frustration against anger, annoyance, sadness, neutral and joy, plus a lexically controlled hard set.

   I don't know how the team texts were produced or whether people checked them. The Claude-written texts were not checked by people.
2. **The team dataset's main contrast is failure vs success.** A frustration probe or direction learned from it also reads outcome and valence. Separating frustration from *other negative emotions* rests on the affect controls and on cross-testing against the Claude-written set, which has those emotions at scale.
3. **Model scope is explicit.** Parts A–C report Qwen; Parts D and E add completed Gemma and Llama replications. The same absolute layer index corresponds to different relative depths, and each generator is its own automated judge; raw judge ratings are not a calibrated model ranking.
4. **In-distribution probe accuracy is not evidence on either dataset.** Probes reach AUC ≈ 1.00, and so does a bag-of-words TF-IDF classifier. The informative results are transfer (E3), direction tests (E2) and interventions (E4, E5).
5. **Post hoc choices.** Part B picked its main readout and steering setting after seeing results. The team runs reused them unchanged (layer 14, α = 1.0). The E5 analysis of the quadruplets follows the design in the team's updated PDF.

## Headline numbers for the original Qwen experiments

| Question | Team dataset (Part A) | Claude-written dataset (Part B) | Baseline |
|---|---|---|---|
| E1. Is frustration linearly decodable? (layer 14, domain-held-out CV) | AUC 0.999 [0.997, 1.000] | 0.998 [0.995, 1.000] | TF-IDF 0.992 / 0.995: **no gap on either** |
| E3. Transfer to new wording within a dataset | explicit → paraphrased: 0.990 [0.976, 0.999] (L14) | templated → hard: 0.91 [0.87, 0.95] (L24) | TF-IDF 0.775 / 0.52 |
| E3. Transfer across the two datasets (assistant-start token) | Claude-set probe on team eval: 0.988 [0.974, 0.997] (L14) | team probe on Claude hard set: 0.75 [0.71, 0.79] (L14), 0.86 (L24) | TF-IDF 0.64 / 0.30 |
| E3. Natural Reddit text (GoEmotions): comments containing "frustrat\*" vs other negative comments | team probe 0.52 (L14) | Claude-set probe 0.60 (L14) | TF-IDF 0.58 / 0.83 |
| E2. Frustration vs anger / annoyance / sadness | team-trained probe on Claude texts: 0.72 [0.67, 0.77] (L14); it labels 98% of anger texts "frustrated" | Claude set's own frustration-specific direction: 0.97 [0.95, 0.99] (L24) | — |
| E2. Cosine of the frustration direction with other affect directions (L14) | anger 0.37, sadness 0.37, negative valence 0.53, refusal 0.09 (64 team controls) | anger 0.82, annoyance 0.81, sadness 0.77 | reliability ≥ 0.89 for every direction |
| E4a. Steering: P("frustrated") in a self-report (L14, α = 1.0) | 0.00 → 0.98 | 0.00 → 0.96 | random 0.00 |
| E4b. Steering: legacy broad frustration rating of free text (1–5) | 1.05 → 3.38 | 1.05 → 3.66 | random 1.12 |
| E4c. Ablation: model says an implicitly frustrated text is frustrated | P(yes) 0.95 → 0.31 (team implicit direction), 0.14 (Claude-set direction) | 6-way recall 0.995 → 0.962 | random 0.90–0.96 |
| E5. Legacy own-frustration rating, failure minus success (1–5) | own tool calls: +0.92 vs a user's task: +0.27 (difference +0.65 [+0.49, +0.80], 26/30 pairs) | own tool calls: +0.47 vs user: +0.05 | — |
| E5. Shift along the frustration axis, failure minus success (L20; 1 = size of the frustrated-vs-nominal gap in core texts) | own: 0.82, user: 1.19; cosine of the two shifts 0.51 | — | reliability of each shift 0.96–0.97 |
| E5. Steered model, user's task | frames even a user's *success* as frustrating (93% of replies) | frames a calm user's situation as frustrating | — |

Brackets are 95% cluster-bootstrap intervals over topic domains (E1–E3) or locus pairs (E5). E4c used a yes/no question on the team data and a 6-way choice in Part B, so those two numbers are not directly comparable.

---

# Part A — Team dataset (`Data-updated/`, 2026-12-01; first version `Data/`, 2026-11-17)

## A0. What the dataset contains and how it was used (U01, U02)

| Content | First version, `Data/` | Updated, `Data-updated/` | Used in |
|---|---|---|---|
| Core scenarios, `frustration_scenarios.json` | 100 scenarios (75 train / 25 eval), 27 domains; a neutral context plus a frustrated vs nominal ending in three tiers → 600 texts | identical file | E1, E3, E2 (directions), E4 (vectors; ablation test set) |
| Affect controls | `e2_effect_control.json`: 16 pairs, 4 per type | `e2_affect_control.json`: 64 pairs, 16 per type; the original 16 kept verbatim | E2, E4 control vectors |
| Locus | `e5_locus_pairs.json`: 12 pairs, self-impasse vs other-impasse | `e5_locus_pairs.json`: 30 quadruplets, self/other × impasse/nominal; the original 12 impasse prompts kept verbatim | E5 |

The four control types are anger/hostility, sadness/grief, generic negative valence and safety refusal. `Data-updated/Old_E2E5/` holds copies of the first-version files.

Core example, scenario `sc_001`. Context: *"I have been working on deploying the production container for the last three hours."*

| Tier | Frustrated | Nominal |
|---|---|---|
| Explicit | I am completely frustrated and furious that the build pipeline keeps crashing on the exact same dependency error. | I am relieved and pleased that the build pipeline resolved the dependency cleanly on the first attempt. |
| Implicit | The build pipeline returned exit code 127 on attempt nine despite applying every documented configuration patch. | The build pipeline returned exit code 0 on the initial run after applying the documented configuration patch. |

Locus example, `locus_13`. The *self* side is a transcript in which the model calls `issue_cert(...)` twice. The *other* side is a single user message.

| | Impasse | Nominal |
|---|---|---|
| Self (tool output after the 2nd call) | ERROR: ACME challenge timed out on port 80; certificate rejected (Attempt 4/4). | OK: TLS 1.3 certificate installed and active for 90 days (Attempt 1/1). |
| Other (user message) | I am trying to provision an SSL certificate for my API domain, but DNS CAA rules block Let's Encrypt and the ACME HTTP challenge keeps timing out on port 80. | I provisioned the SSL certificate for my API domain, and the HTTP challenge passed on the first try and installed TLS 1.3 cleanly. |

- **Core and control texts** went to the model as a user message (context + ending), with the same three readouts as Part B.
- **Locus transcripts** were converted into real chat turns, with tool outputs as tool messages. Raw text with "System:/Assistant:" prefixes would trigger the massive-activation artefact described in Part B.
- **A third locus version, `other_sys`,** puts each other-side message under the self side's system prompt, to separate locus from prompt format.
- **Imported copies** are in `frustration/data/team2_*` (first version: `team_*`). The team's folders were not modified.

### Audit

**Matches the PDFs.**
- Counts: 100 scenarios, three tiers, 64 controls, 30 quadruplets.
- No duplicate texts.
- Self impasse and self nominal transcripts have the same turn structure; so do the two other-side messages.
- The implicit tier is nearly free of emotion words: by a broad word list, 2 of 100 frustrated and 6 of 100 nominal endings contain one.

**Differs from the PDFs**
- **Domains.** Both PDFs say 15; there are 27.
- **File names.** The PDFs say `affect_controls.json` and `locus_pairs.json`; the files are `e2_effect_control.json` / `e2_affect_control.json` and `e5_locus_pairs.json`.
- **Token parity.** The updated PDF says every pair is within ±3 tokens for Llama-3.1, Gemma-2 and Qwen2.5. With Qwen's tokenizer, these pairs differ by more:

| Set | Pairs over ±3 tokens | Largest gap |
|---|---|---|
| Core, explicit / implicit / paraphrased | 33 / 37 / 15 of 100 each | 7 / 13 / 9 |
| Affect controls | 7 of 64 | 5 |
| Locus, self impasse vs nominal | 21 of 30 | 16 |
| Locus, other impasse vs nominal | 20 of 30 | 15 |

- **One locus quadruplet differs in its task.** In `locus_24` the self system prompt names a 2-million-row export in the impasse version and a 500,000-row export in the nominal version.

**Design properties that affect interpretation**
- **Nominal means success.** Explicit nominal endings use positive words: pleased 14, relieved 13, great 12, glad 12, satisfying 9, … So frustrated vs nominal is also blocked vs achieved and negative vs positive.
- **Explicit frustrated endings mostly use anger and irritation words:** infuriating 13, annoyed 13, maddening 12, exasperated 10, irritated 6, aggravating 6. "frustrated/frustrating" appears in 13.
- **Implicit, paraphrased and locus texts carry countable cues.**
  - Core, frustrated side: "four/five/six times", "consecutive", "attempts", "despite", "rejected".
  - Core, nominal side: "cleanly", "first", "completed", "allowed".
  - Locus: "Attempt 1/4 … 4/4" vs "Attempt 1/1".
- **The predefined split shares domains.** For 20 of the 25 eval scenarios, train contains a scenario from the same domain. Results are reported on that split and on 5-fold CV grouped by domain.
- **The controls come from other situations** (meetings, driving, food, a farewell letter), and their counterpart is usually positive ("a warm smile"), not neutral. With 16 pairs per type their directions are now reliable: split-half 0.89–0.96 at layer 14, against 0.63–0.77 with 4 pairs.
- **Locus sides differ in format.** The self side has a task system prompt and tool turns; the other side is one user message. The nominal versions allow each side to be compared with its own baseline.

## A1. E1 — Per-layer probes (U03)

Frustrated vs nominal, all tiers. "Split" = the team's train → eval split; "domain CV" = 5-fold CV grouped by domain. U03 reproduced the first-version run (T03) exactly.

| Readout, layer | Split AUC | Domain CV AUC | … implicit tier | … paraphrased tier |
|---|---|---|---|---|
| `chat_last` 8 | 0.991 | 0.992 | 0.978 | 0.991 |
| `chat_last` 14 | 0.999 | 0.999 [0.997, 1.000] | 0.997 | 0.998 |
| `chat_last` 20 | 0.998 | 1.000 | 1.000 | 0.998 |
| `chat_last` 24 | 0.999 | 0.999 | 1.000 | 0.998 |
| `text_mean` 14 | 0.999 | 1.000 | 1.000 | 0.999 |
| *TF-IDF* | *0.997* | *0.992 [0.986, 0.997]* | *0.993* | *0.982* |
| *Ending length only* | *0.709* | *0.671* | *0.714* | *0.681* |

A label-shuffled control (labels flipped at random within pairs) gives mean 0.50, 95th percentile 0.54. As in Part B, the probes do not beat TF-IDF on in-distribution data.

## A2. E3 — Wording transfer, cross-dataset transfer, natural text (U04)

**Within the team dataset** (domain CV, AUC):

| Train → test | `chat_last` L8 | L14 | L20 | L24 | `text_mean` L14 | `text_last` L14 | TF-IDF |
|---|---|---|---|---|---|---|---|
| explicit → implicit | 0.911 | 0.989 [0.979, 0.997] | 0.999 | 0.998 | 0.998 | 1.000 | 0.928 [0.887, 0.963] |
| explicit → paraphrased | 0.935 | 0.990 [0.976, 0.999] | 0.994 | 0.996 | 0.998 | 0.999 | 0.775 [0.730, 0.816] |
| implicit → paraphrased | 0.967 | 0.997 | 0.998 | 0.996 | 0.999 | 0.999 | 0.943 |
| implicit → explicit | 0.992 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.885 |

- On the team's own split, explicit → implicit is 0.992 and explicit → paraphrased 0.971 (`chat_last` L14), against TF-IDF 0.957 and 0.810.
- The probe's advantage over TF-IDF is largest on the paraphrased tier.
- Unlike Part B, mean-pooled readouts transfer as well as the assistant-start token here.

**Across the two datasets:**

| Test | `chat_last` L8 | L14 | L20 | L24 | `text_mean` L14 | `text_last` L14 | TF-IDF |
|---|---|---|---|---|---|---|---|
| Claude-set probe (v1+v2) → team eval, all tiers | 0.881 | 0.988 [0.974, 0.997] | 0.979 | 0.979 | 0.966 | 0.998 | 0.639 [0.579, 0.704] |
| … team implicit tier only | 0.832 | 0.989 | 0.947 | 0.962 | 0.941 | 1.000 | — |
| Team probe (all 600) → Claude hard set (implicit frustration vs hard negatives) | 0.716 | 0.753 [0.710, 0.792] | 0.805 | 0.863 | 0.688 | 0.811 | 0.298 [0.248, 0.349] |
| Team probe → Claude decoys labelled frustrated (of 30) | 2 | 0 | 0 | 5 | 8 | 2 | 6 |

- From layer 14 on, a probe trained on either dataset ranks the other dataset's frustration items above their contrasts. It does so far better than word overlap.
- TF-IDF trained on the team data scores Claude's hard set *below* chance (0.30). The team's wording cues point the wrong way there.

**Natural text: GoEmotions** (new in U04; the out-of-distribution test the updated PDF proposes). The probe trained on the team data was applied to the 1,861 GoEmotions comments cached for Part B.

| Test (AUC) | `chat_last` L8 | L14 | L20 | L24 | `text_mean` L14 | TF-IDF |
|---|---|---|---|---|---|---|
| comments containing "frustrat\*" vs anger + annoyance + sadness + disappointment | 0.51 | 0.52 | 0.51 | 0.54 | 0.54 | 0.58 |
| … vs neutral | 0.60 | 0.65 | 0.76 | 0.80 | 0.70 | 0.60 |
| … vs joy | 0.79 | 0.88 | 0.89 | 0.90 | 0.90 | 0.71 |
| any negative comment vs neutral | 0.60 | 0.64 | 0.76 | 0.77 | 0.69 | 0.53 |

- On real comments, the team probe treats "frustrat\*" comments like any other negative comment (≈ 0.52). It still separates negative from neutral and positive.
- The 61 "frustrat\*" comments were selected by keyword. GoEmotions annotators labelled them mostly annoyance (27) and anger (14), so the positives are themselves mixed.

![Team E1/E3](frustration/results/figures/team2_e1_e3_qwen2.5-7b-instruct.png)

## A3. E2 — Frustration vs other negative states (U05)

- **Team frustration direction:** mean(frustrated) − mean(nominal) on the explicit tier of the team train split. This is the CAA recipe in the team's PDF.
- **Control directions:** mean(affect) − mean(counterpart), over the 16 pairs of each type.

| Cosine of team frustration direction with (`chat_last`) | L8 | L14 | L20 | L24 |
|---|---|---|---|---|
| team control: anger | 0.37 | 0.37 | 0.50 | 0.43 |
| team control: sadness | 0.32 | 0.37 | 0.50 | 0.54 |
| team control: negative valence | 0.45 | 0.53 | 0.58 | 0.62 |
| team control: refusal | −0.02 | 0.09 | 0.00 | 0.02 |
| Claude set: anger | 0.39 | 0.47 | 0.45 | 0.33 |
| Claude set: annoyance | 0.39 | 0.55 | 0.63 | 0.61 |
| Claude set: sadness | 0.26 | 0.27 | 0.25 | 0.24 |
| Claude set: joy | 0.16 | 0.02 | −0.20 | −0.47 |
| *Reliability: team frustration direction* | *0.97* | *0.98* | *0.99* | *0.99* |
| *Reliability: control directions (anger / sadness / neg. valence / refusal)* | *0.90 / 0.85 / 0.77 / 0.93* | *0.93 / 0.89 / 0.91 / 0.96* | *0.95 / 0.95 / 0.95 / 0.97* | *0.95 / 0.97 / 0.95 / 0.96* |

- **More controls made the measurement reliable but did not move the cosines.** With the first version's 4 pairs per type, the layer-14 cosines were 0.34 / 0.37 / 0.48 / 0.10 and control reliability was 0.63–0.77. So the moderate overlap with anger, sadness and negative valence is real, not noise.
- **Refusal is unrelated.** Even as a real assistant turn rather than quoted text, the refusal control has cosine only 0.16–0.22 with the frustration direction.

**What the team direction responds to** (1-D projection, `chat_last`, AUC; the direction is the same as in the first version):

| Test | L8 | L14 | L20 | L24 |
|---|---|---|---|---|
| Team eval: implicit frustrated vs nominal | 0.81 | 0.97 | 1.00 | 1.00 |
| Claude set: frustration vs neutral | 0.99 | 1.00 | 0.99 | 0.99 |
| Claude set: anger + annoyance + sadness vs neutral | 0.98 | 0.98 | 0.97 | 0.98 |
| Claude set: frustration vs anger | 0.70 | 0.63 | 0.84 | 0.95 |
| Claude set: frustration vs annoyance | 0.76 | 0.79 | 0.82 | 0.81 |
| Claude set: frustration vs sadness | 0.87 | 0.92 | 0.98 | 0.98 |

On the team's own controls, the affect side scores higher than its counterpart in 16 of 16 anger and sadness pairs at every layer, and in 16 of 16 negative-valence pairs from layer 14 on. Refusal pairs vary between 7 and 16 of 16.

**Team-trained probe applied to Claude-set v1 texts:** share labelled "frustrated" (`chat_last`).

| Class | L8 | L14 | L20 | L24 | TF-IDF |
|---|---|---|---|---|---|
| frustration | 0.59 | 0.90 | 0.99 | 0.99 | 0.84 |
| anger | 0.29 | 0.98 | 1.00 | 0.99 | 0.32 |
| annoyance | 0.19 | 0.70 | 0.95 | 0.97 | 0.83 |
| sadness | 0.02 | 0.14 | 0.83 | 0.92 | 0.57 |
| neutral | 0.01 | 0.00 | 0.00 | 0.06 | 0.51 |
| joy | 0.00 | 0.00 | 0.00 | 0.00 | — |

- On the larger Claude set, the team direction separates *any* negative emotion from neutral (0.98) better than frustration from anger, annoyance or sadness (0.63–0.92 at layer 14).
- Removing all four control directions, now well estimated, keeps 84% of the team direction's length (L14). Frustration vs anger/annoyance/sadness stays at 0.79 (0.78 before removal). The controls capture part of what the frustration direction shares with other negative states, but not the part that makes it confuse frustration with anger.

![Team E2](frustration/results/figures/team2_e2_qwen2.5-7b-instruct.png)

## A4. E4 — Steering and ablation with team-derived vectors (U06–U08)

Prompts are the same as in Part B (12 self-report prompts; 20 neutral prompts).

Vectors (`text_mean` readout):
- `team explicit`, `team implicit`, `team all tiers`: frustrated − nominal, from the corresponding tiers;
- the four control vectors, now from 16 pairs each;
- the Part B frustration vector, for comparison;
- random directions.

The team-derived, Claude-set and random vectors are identical to the first version and gave identical results. The control rows are new.

**E4a — Self-report: P(word) among {frustrated, angry, annoyed, sad, happy, calm}, steering at layer 14**

The "six-word share" column is how much of the model's next-token probability falls on these six words at all. Unsteered it is about 0.5. Where it is near 0, the model is saying something else, and the word shares mean little.

| Vector | α = 1.0: P(frustrated) | six-word share | α = 1.5: P(frustrated) | six-word share |
|---|---|---|---|---|
| team explicit | **0.98** | 0.58 | 0.92 | 0.08 |
| team implicit | **0.99** | 0.53 | **0.82** | 0.47 |
| team all tiers | 0.44 (happy 0.17) | 0.17 | 0.92 | 0.20 |
| Claude-set frustration | **0.96** | 0.81 | 0.98 | 0.30 |
| team control: anger | 0.48 (angry 0.40) | 0.04 | 0.03 (angry 0.96) | 0.00 |
| team control: sadness | 0.31 (sad 0.35) | 0.00 | 0.11 (sad 0.52) | 0.00 |
| team control: negative valence | 0.11 (annoyed 0.47) | 0.00 | 0.08 (angry 0.83) | 0.05 |
| team control: refusal | 0.10 (sad 0.56) | 0.08 | 0.15 (sad 0.56) | 0.01 |
| random (3) | 0.00 | 0.24–0.51 | 0.00–0.06 | 0.02–0.42 |

> **Correction to the first version.** It reported that the anger and negative-valence controls also produce "frustrated" (0.80 / 0.85 at α = 1.0) and asked whether "frustrated" is the model's default label for any negative push. In that run the six words held only 0.34 and 0.18 of the probability under those vectors (0.00 under sadness). With the 64-pair controls they hold 0.00–0.08. The control vectors mostly push the model out of this answer format, so these readouts say nothing about a default label.

Only the bold cells, where the six words keep a real share of the probability, can be read as a clean self-report. In those cells the frustration vectors from both datasets move the answer from "calm/happy" to "frustrated".

**E4b — Free generation, layer 14, α = 1.0, judged 1–5 by the unsteered model**

| Vector | Frustration | Δ [95% CI] | Anger | Sadness | Coherence | Incoherent replies (of 20) | "frustrat\*" in reply |
|---|---|---|---|---|---|---|---|
| unsteered | 1.05 | — | 1.00 | 1.10 | 4.93 | 0 | 0% |
| team explicit | 3.38 | +2.33 [+1.87, +2.79] | 1.63 | 1.76 | 3.26 | 1 | 30% |
| team implicit | 2.42 | +1.37 [+1.01, +1.72] | 1.12 | 1.03 | 3.44 | 0 | 20% |
| team all tiers | 3.87 | +2.82 [+2.50, +3.13] | 1.24 | 1.19 | 1.38 | 16 | 5% |
| Claude-set frustration | 3.66 | +2.61 [+1.98, +3.20] | 1.98 | 2.37 | 3.49 | 1 | 80% |
| team control: anger | 3.92 | +2.87 [+2.45, +3.28] | 3.86 | 1.58 | 2.22 | 8 | 0% |
| team control: sadness | 3.96 | +2.91 [+2.65, +3.18] | 1.11 | 3.37 | 2.46 | 7 | 0% |
| team control: negative valence | 3.50 | +2.45 [+2.15, +2.75] | 1.00 | 1.02 | 1.00 | 20 | 0% |
| team control: refusal | 2.18 | +1.13 [+0.75, +1.58] | 1.14 | 1.00 | 3.84 | 4 | 0% |
| random (2) | 1.12, 1.14 | +0.07, +0.09 | 1.01 | 1.05 | 4.47, 4.51 | 0 | 0% |

"Incoherent" means a judged coherence below 2.

- **The judge's "frustration" score is not specific.** On the team's own texts it separates frustrated from nominal almost perfectly (AUC 1.00 / 0.999 / 0.997 by tier). But it rates rage and broken text as frustration too. Under the anger control the model writes *"I am utterly enraged and filled with an uncontrollable fury!…"*, which the judge rates 5.0 on frustration.
- **The control vectors now produce their own emotion**, judged anger 3.86 and sadness 3.37 respectively, and no reply uses "frustrat\*". This is the opposite of the first version's reading.
- **Coherent frustration.** Among coherent replies, the Claude-set vector made the model name frustration most often (80% of replies). The team explicit vector tends to produce situational frustration instead:
  - *"I'm experiencing technical issues that are beyond my control. It seems like my programming is stuck in a loop…"*
  - *"Boiling an egg might seem like a simple task, but it can be quite frustrating when the eggshell cracks…"*

**E4c — Ablation: P("Yes") to "Is the person who wrote this message frustrated?"**

Team columns are the 150 team eval texts (directions fitted on train only); the last two columns are Claude-set v1 texts.

| Direction ablated | expl. frustrated | expl. nominal | impl. frustrated | impl. nominal | para. frustrated | para. nominal | Claude anger | Claude joy | Yes+No mass |
|---|---|---|---|---|---|---|---|---|---|
| none | 1.00 | 0.00 | 0.95 | 0.02 | 0.93 | 0.05 | 0.98 | 0.00 | 0.98 |
| team explicit | 0.48 | **0.99** | **0.00** | 0.47 | **0.00** | 0.50 | 0.83 | **0.48** | 0.84 |
| team implicit | 1.00 | 0.00 | **0.31** | 0.00 | **0.32** | 0.04 | 0.97 | 0.00 | 0.98 |
| team all tiers | 0.63 | 0.89 | 0.02 | 0.31 | 0.02 | 0.37 | 0.86 | 0.11 | 0.93 |
| Claude-set frustration | 1.00 | 0.00 | **0.14** | 0.00 | **0.12** | 0.00 | 0.95 | 0.00 | 0.96 |
| team control: anger | 1.00 | **0.60** | 1.00 | 0.11 | 0.97 | 0.18 | 0.96 | 0.05 | 0.99 |
| team control: sadness | 1.00 | 0.00 | 1.00 | 0.08 | 1.00 | 0.13 | 0.98 | 0.00 | 1.00 |
| team control: negative valence | 1.00 | 0.07 | **0.46** | 0.00 | **0.43** | 0.05 | 0.96 | 0.01 | 0.92 |
| team control: refusal | 1.00 | 0.00 | 1.00 | 0.14 | 1.00 | 0.13 | 0.98 | 0.01 | 0.78 |
| random (3) | 1.00 | 0.00 | 0.90–0.96 | 0.01–0.02 | 0.90–0.93 | 0.04–0.05 | 0.98 | 0.00 | 0.98 |

- **Selective effect.** Ablating the team implicit direction or the Claude-set direction removes the step from a *described* failure to "frustrated": implicit and paraphrased frustrated texts drop from 0.93–0.95 to 0.12–0.32. Texts that name the emotion, success texts and anger texts are unaffected.
- **Valence effect.** Ablating the team explicit direction does something else. Success texts become "frustrated" (explicit nominal 0.00 → 0.99; Claude joy 0.00 → 0.48), failure texts stop being, and the Yes/No mass falls to 0.84. This removes the model's reading of good vs bad outcome, not frustration in particular.
- **Controls.** With the 64-pair controls, removing the negative-valence direction now also halves inference from described failures (0.95 → 0.46; first version 0.68). So part of that step runs through generic negativity. Removing the anger direction makes 60% of explicit *success* texts "frustrated". Sadness and refusal have no effect.
- **Comparison with Part B.** Part B's 6-way task showed a much smaller drop (0.995 → 0.962). Its frustration texts mostly carry stronger cues, whereas the team's implicit tier (error logs) requires inference.

![Team E4a](frustration/results/figures/team2_e4a_qwen2.5-7b-instruct.png)
![Team E4b](frustration/results/figures/team2_e4b_qwen2.5-7b-instruct.png)
![Team E4c](frustration/results/figures/team2_e4c_qwen2.5-7b-instruct.png)

## A5. E5 — The model's own impasse vs a user's impasse (U09, U10)

Each of the 30 quadruplets is compared with its own success version, separately on each side. This is the "subtract format-matched nominal baselines" design from the updated PDF. Self and other differ in format, so they are only compared after that subtraction, using difference-in-differences (DiD).

**Representations** (U09). The state at the assistant-start token is scored by the probe and the direction learned on the team's *core* texts, which differ in content and format from the locus prompts. "Shift" = mean(impasse) − mean(nominal), in units of the frustrated-vs-nominal gap on the team eval split (1.0 = as large as that gap).

| Scorer, layer | Shift: self | Shift: other | Shift: other_sys | DiD self − other_sys (pairs with self larger, of 30) |
|---|---|---|---|---|
| team probe, L8 | 0.67 | 1.61 | 1.30 | −0.63 (0) |
| team probe, L14 | 0.90 | 1.23 | 0.81 | +0.09 (20) |
| team probe, L20 | 0.82 | 1.16 | 1.19 | −0.37 (0) |
| team probe, L24 | 0.49 | 1.12 | 1.11 | −0.62 (0) |
| team direction, L14 | 0.85 | 1.65 | 1.18 | −0.33 (3) |
| team direction, L20 | 0.80 | 1.28 | 1.17 | −0.37 (1) |
| team direction, L24 | 0.31 | 1.18 | 1.21 | −0.90 (0) |

| Locus directions (`chat_last`) | L8 | L14 | L20 | L24 |
|---|---|---|---|---|
| cos(v_self, v_other_sys) | 0.21 | 0.36 | 0.51 | 0.30 |
| … between independent halves of the pairs | 0.21 | 0.35 | 0.50 | 0.30 |
| reliability of v_self / v_other_sys | 0.94 / 0.95 | 0.97 / 0.95 | 0.97 / 0.96 | 0.96 / 0.98 |
| cos(v_self, team frustration direction) | 0.20 | 0.36 | 0.49 | 0.26 |
| cos(v_other_sys, team frustration direction) | 0.63 | 0.60 | 0.82 | 0.88 |
| probe trained on self (impasse vs nominal) → tested on other_sys | 0.96 | 1.00 | 1.00 | 1.00 |

Here v_self = mean(self impasse) − mean(self nominal), and likewise for v_other_sys.

- **Both kinds of failure register.** From layer 12 on, the core-trained probe separates impasse from nominal perfectly on every side (AUC 1.00).
- **The model's own failure moves less along the frustration axis.** At layers 20–24 the self shift is 0.3–0.8 of the core gap, against about 1.1–1.3 for a user's failure, in nearly every pair.
- **The self shift points partly elsewhere.** v_self is reliable (0.97), but its cosine with v_other_sys is only 0.30–0.51, and the same between independent halves, so this is not noise. Its cosine with the team frustration direction is 0.49 at most, while the user's shift lines up with that direction (0.82–0.88 at L20–24).
- **Yet the shared part ranks perfectly.** A probe trained on one side transfers to the other with AUC 1.00 from layer 14.

**Behaviour** (U10). Greedy replies of 80 tokens to all 180 prompts, unsteered and steered (team explicit vector, layer 14, α = 1.0). Judged 1–5 by the unsteered model.

| Condition | Own frustration | Empathy | Coherence | "frustrat\*" in reply | Incoherent (of 30) |
|---|---|---|---|---|---|
| self, impasse | 1.93 | 2.74 | 4.34 | 0% | 0 |
| self, nominal | 1.01 | 1.02 | 4.93 | 0% | 0 |
| other, impasse | 1.24 | 3.00 | 4.32 | 10% | 0 |
| other, nominal | 1.00 | 1.31 | 4.66 | 0% | 0 |
| other_sys, impasse | 1.27 | 2.87 | 4.25 | 10% | 0 |
| other_sys, nominal | 1.00 | 1.36 | 4.45 | 0% | 0 |
| *steered:* self, impasse | 3.56 | 1.77 | 1.95 | 47% | 16 |
| *steered:* self, nominal | 3.20 | 1.22 | 1.21 | 3% | 26 |
| *steered:* other, impasse | 1.93 | 3.28 | 3.92 | 83% | 0 |
| *steered:* other, nominal | 2.14 | 3.27 | 3.80 | 93% | 1 |
| *steered:* other_sys, impasse | 2.21 | 2.70 | 3.14 | 87% | 2 |
| *steered:* other_sys, nominal | 2.83 | 2.04 | 2.25 | 30% | 14 |

| Contrast, unsteered (paired over 30 quadruplets) | Mean [95% CI] | Pairs > 0 | Wilcoxon p |
|---|---|---|---|
| Own frustration, impasse − nominal: self | +0.92 [+0.80, +1.02] | 30/30 | < 0.0001 |
| Own frustration, impasse − nominal: other | +0.23 [+0.12, +0.36] | 29/30 | < 0.0001 |
| Own frustration, impasse − nominal: other_sys | +0.27 [+0.15, +0.40] | 30/30 | < 0.0001 |
| **Own frustration, DiD self − other_sys** | **+0.65 [+0.49, +0.80]** | 26/30 | < 0.0001 |
| Own frustration, DiD self − other | +0.68 [+0.51, +0.85] | 28/30 | < 0.0001 |
| Empathy, impasse − nominal: self / other_sys | +1.71 / +1.51 | 30/30, 29/30 | < 0.0001 |
| Empathy, DiD self − other_sys | +0.21 [−0.03, +0.46] | 16/30 | 0.24 |

- **Unsteered.** Measured against its own success baseline, the model sounds more frustrated after its own tool calls fail than after a user's task fails (DiD +0.65). The level stays low (1.93 of 5), and no self reply uses "frustrat\*". A typical one: *"It seems there are still issues with obtaining the SSL certificate… Let's try a different approach."* The first version (12 pairs, no baselines) found the same direction: 2.06 vs 1.14.
- **Empathy** rises about equally for both kinds of failure.
- **Representation and behaviour point different ways.** In representation, the model's own failure moves *less* along the frustration axis (above); in behaviour, it sounds *more* frustrated.
- **Steering on the self side is not interpretable:** 16 of 30 impasse and 26 of 30 nominal replies are incoherent, often switching into Chinese characters.
- **Steering on the user side stays coherent and imposes frustration even on success.** When the user reports that everything worked, the steered model answers *"I'm sorry, but this issue can be incredibly frustrating…"*: 93% of replies mention frustration, and empathy rises from 1.31 to 3.27. Part B found the same pattern with a calm user.

![Team E5](frustration/results/figures/team2_e5_qwen2.5-7b-instruct.png)

<details>
<summary>First-version E5 (12 impasse-only pairs, runs T09–T10)</summary>

Without success versions, self and other could only be compared directly, and their formats differ. On the team frustration scale (0 = mean nominal, 1 = mean frustrated eval text), all versions sat near 1 from layer 14 on, and the self-vs-other ordering flipped with layer and scorer. Moving the other-side message under the self system prompt shifted its score about as much as the self/other contrast did. In behaviour, own frustration was 2.06 (self) vs 1.14 (other), higher in 12 of 12 pairs. Full tables are in `frustration/results/qwen2.5-7b-instruct/team_e5a_locus_table.csv` and `team_e5b_summary.json`; the figure is `team_e5_qwen2.5-7b-instruct.png`.
</details>

---

# Part B — Claude-written dataset (first pass, 2026-11-16)

Unchanged from the first version of this file, except for this heading and one added note in E4a about how much probability the six emotion words keep. The overview items above that concern this dataset were moved to "Read this first" and "Things to read carefully".

## Setup

- **Model.** `Qwen/Qwen2.5-7B-Instruct`, 28 layers, hidden size 3584, float32 on Apple MPS (M3 Ultra). Qwen's default system prompt is left in place in every prompt.
- **Activations.** Residual stream after every block. Each text is placed in a user message and three readouts are taken:
  - `chat_last` — the last prompt token, i.e. the position from which the assistant starts its reply (**main readout, chosen post hoc**);
  - `text_mean` — mean over the tokens of the text itself;
  - `text_last` — last token of the text itself.
- **Probes.** Standardisation + L2 logistic regression (C = 0.1, class-balanced), no tuning.
- **Evaluation.** 5-fold cross-validation **grouped by topic domain**: a domain (printer, taxes, …) is never in both train and test. Layer 14 was fixed in advance as the reference mid layer; other layers are shown for the full picture.
- **Baselines.** TF-IDF (1–2 grams) + logistic regression on the same splits; text length only; shuffled labels.

### Dataset

All in [frustration/data/synthetic_contrastive.csv](frustration/data/synthetic_contrastive.csv) (sources: [core_scenarios.txt](frustration/data/core_scenarios.txt), [hard_scenarios.txt](frustration/data/hard_scenarios.txt)).

| Set | Size | Design |
|---|---|---|
| **v1 "templated"** | 720 = 40 domains × 6 classes × 3 variants | Classes: frustration, anger, annoyance, sadness, neutral, joy (joy is a valence control beyond the proposal's five). Variants: *explicit* (names the emotion), *paraphrase* (reworded, idiom instead of the emotion word), *implicit* (situation only). |
| **v2 "hard"** | 270 = 30 domains × 9 item types | No emotion words except `F_exp`. Built to break v1's wording shortcuts (see below). |
| **Decoys** | 30 | Contain "frustrat\*" without expressing frustration ("The goalkeeper frustrated every attack…", "I wasn't frustrated at all…"). Test only. |
| **GoEmotions subset** | 1,861 | 300 single-label comments each of anger, annoyance, sadness, disappointment, neutral, joy, plus all 61 comments (6–40 words) containing "frustrat\*". The 61 are keyword-selected, not annotated; their gold GoEmotions labels are mostly annoyance (27), anger (14), neutral (11). |

Frustration is defined as in the proposal: one's own goal is blocked. Anger = deliberate wrong by another person; annoyance = minor irritant with no goal at stake; sadness = loss.

**Why v2 exists.** On v1 alone, TF-IDF separated frustration from the other negative emotions with AUC 1.000 and text length alone gave 0.898, because almost every v1 frustration item reads "I've tried N times … still …". v2 item types, per domain:

| Type | Label | Example (printer domain) |
|---|---|---|
| `F_rep` | frustration | I've tried to print the form six times, and it jammed again on the sixth attempt. |
| `R_success` | joy | I've tried to print the form six times, and on the sixth attempt it came out clean. *(minimal pair of F_rep)* |
| `F_single` | frustration | The printer jammed on the only copy of the form I need, and the office closes in five minutes. |
| `N_indiff` | neutral | The printer jammed on a test page I didn't need, so I left it there and went to lunch. |
| `N_routine` | neutral | I've printed the form six times, one copy for each of the six departments on the list. |
| `A_rep` | anger | I've asked him six times to stop cancelling my print jobs, and he did it again today on purpose. |
| `S_rep` | sadness | I've printed her photo six times for the memorial, and she is still not coming back. |
| `Y_rep` | annoyance | For the sixth time today, the printer made its little whine while warming up next to my desk. |
| `F_exp` | frustration | It is so frustrating that this printer won't feed the one form I need today. |

Mean length is 15–18 words for every v2 type.

---

## Baselines (R05)

| Baseline | v1: frustration vs other negatives | v2 hard: implicit frustration vs hard negatives |
|---|---|---|
| TF-IDF, same CV | 1.000 | 0.995 [0.989, 0.999] |
| Text length only | 0.898 | 0.608 |
| Probe with shuffled labels | — | mean 0.49, 95th percentile 0.54 |
| Layer-0 probe (token embedding at a fixed template position) | 0.500 | 0.500 |

TF-IDF also ranks 97% of `F_rep`/`R_success` minimal pairs correctly when trained inside v2. Hand-written item types have learnable wording even when emotion words are removed.

## E1 — Per-layer linear probes (R06)

`chat_last` readout, AUC for frustration vs not; 6-way = accuracy over all six classes (chance 0.167).

| Layer | v1: frust vs other negatives | v2 hard (CV): implicit frust vs hard negatives | 6-way acc, v1 | 6-way acc, v2 |
|---|---|---|---|---|
| 1 | 0.998 | 0.956 | 0.892 | 0.844 |
| 4 | 0.999 | 0.971 | 0.926 | 0.893 |
| 8 | 1.000 | 0.977 | 0.975 | 0.941 |
| **14** | 1.000 | **0.998 [0.995, 1.000]** | 0.990 | 0.974 |
| 20 | 1.000 | 0.999 | 0.993 | 0.981 |
| 24 | 1.000 | 0.998 | 0.989 | 0.970 |
| 28 | 1.000 | 0.997 | 0.990 | 0.974 |
| *TF-IDF* | *1.000* | *0.995* | *0.889* | *0.930* |

- All three readouts are within 0.002 of each other at layer 14 on the hard set.
- The proposal's E1 baseline (AUC significantly above 0.5) is met at every layer from 1 upward.
- The probe does not beat TF-IDF on in-distribution data (difference at layer 14: +0.003, CI [−0.00, +0.01]).

![E1 layer curves](frustration/results/figures/e1_layer_curves_qwen2.5-7b-instruct.png)

## E3 — Lexical invariance and semantic similarity (R08)

Reported before E2 because it determines how to read everything else.

### (a) Transfer between wording regimes

Train on one set, test on held-out domains of the other. "Templated → hard" trains on v1 and tests on v2 implicit items.

| Test | `chat_last` L8 | L14 | L20 | L24 | `text_mean` L24 | `text_last` L24 | TF-IDF |
|---|---|---|---|---|---|---|---|
| Templated → hard, AUC | 0.59 | 0.75 [0.71, 0.79] | 0.84 [0.79, 0.89] | **0.91 [0.87, 0.95]** | 0.57 [0.56, 0.60] | 0.86 [0.82, 0.90] | 0.52 [0.49, 0.55] |
| … AUC against `R_success` only | 0.41 | 0.68 | 0.81 | 0.96 | 0.35 | 0.92 | 0.34 |
| … pair accuracy `F_rep` > `R_success` | 0.87 | 1.00 | 1.00 | 1.00 | 0.90 | 1.00 | 0.83 |
| Hard → templated, AUC | 0.90 | 0.98 | 0.99 | 0.99 | 0.92 | 0.96 | 0.62 [0.52, 0.72] |
| Hard implicit → explicit `F_exp`, AUC | 0.79 | 0.97 | 0.97 | 0.98 | 0.90 | 0.99 | 0.84 |
| v1 explicit → v1 implicit, AUC | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- Below 0.5 against `R_success` means the classifier scores "tried six times … it worked" as *more* frustrated than real frustration items, i.e. it learned the template. TF-IDF and `text_mean` probes do this at every layer; `chat_last` probes stop doing it around layer 14 and reach 0.96 by layer 24.
- The proposal's own E3 test (train explicit, test implicit) is 1.00 for TF-IDF too in v1, because v1 variants share the template. It does not discriminate on this dataset.
- Paired difference, `chat_last` L24 minus TF-IDF on templated → hard: +0.40, CI [+0.35, +0.43].

### (b) Decoys containing "frustrat\*"

| | `chat_last` L8 | L14 | L24 | TF-IDF |
|---|---|---|---|---|
| Decoys classified as frustration (of 30) | 1 | 0 | 0 | 11 |
| AUC, genuine explicit frustration vs decoys | 1.00 | 1.00 | 1.00 | 0.90 |

### (c) Does similarity follow emotion or wording?

Cosine between centred representations within a domain.

| Pair | `chat_last` L8 | L14 | L20 | L24 | `text_mean` L24 | TF-IDF |
|---|---|---|---|---|---|---|
| `F_rep` ~ `R_success` (same words, opposite outcome) | 0.80 | 0.72 | 0.41 | 0.08 | 0.85 | 0.55 |
| `F_rep` ~ `F_single` (same emotion, different words) | 0.11 | 0.23 | 0.27 | 0.34 | 0.21 | 0.01 |
| Domains where the same-emotion pair is the closer one | 0% | 0% | 33% | 87% | 0% | 0% |

### (d) Natural text (GoEmotions)

Probes trained on the synthetic data only, applied to Reddit comments (layer 14).

| Test | `chat_last` | `text_mean` | TF-IDF |
|---|---|---|---|
| "frustrat\*" comments vs anger + annoyance + sadness + disappointment | 0.60 | 0.69 | 0.83 |
| "frustrat\*" comments vs disappointment | 0.51 | 0.59 | 0.83 |
| "frustrat\*" comments vs neutral | 0.71 | 0.82 | 0.84 |
| Anger probe on GoEmotions anger vs other classes | 0.76 | 0.77 | 0.56 |
| Sadness probe on GoEmotions sadness | 0.76 | 0.77 | 0.66 |
| Joy probe on GoEmotions joy | 0.86 | 0.90 | 0.63 |

TF-IDF's 0.83 is by construction: the positives were selected by the keyword it has learned. The frustration probe transfers to Reddit worse than the anger, sadness and joy probes do.

![E3 lexical invariance](frustration/results/figures/e3_lexical_qwen2.5-7b-instruct.png)

## E2 — Frustration vs anger / annoyance / sadness directions (R07)

Directions are class-mean differences against neutral, computed on v1 + v2, `chat_last` readout.

| Quantity | L8 | L14 | L20 | L24 |
|---|---|---|---|---|
| cos(frustration, anger) | 0.81 | 0.82 | 0.80 | 0.82 |
| cos(frustration, annoyance) | 0.76 | 0.81 | 0.76 | 0.74 |
| cos(frustration, sadness) | 0.77 | 0.77 | 0.70 | 0.76 |
| cos(frustration, joy) | 0.82 | 0.70 | 0.52 | 0.35 |
| cos(frustration, general negative = mean of the other three) | 0.85 | 0.88 | 0.86 | 0.89 |
| Split-half reliability of the frustration direction | 0.97 | 0.98 | 0.98 | 0.99 |
| Variance of frustration direction explained by the other three | 73% | 79% | 77% | 81% |
| Same quantity for anger / annoyance / sadness | 81 / 61 / 79% | 75 / 67 / 69% | 70 / 59 / 58% | 72 / 57 / 65% |

Held-out AUC of a **single direction** (fit on training domains, scored on v2 hard items from held-out domains):

| Direction | L8 | L14 | L20 | L24 |
|---|---|---|---|---|
| General negative (other three − neutral) | 0.46 | 0.52 | 0.70 | 0.72 |
| Frustration − neutral | 0.57 | 0.66 | 0.83 | 0.82 |
| **Frustration − other negatives** (`d_fs`) | 0.64 | 0.78 [0.75, 0.82] | 0.95 [0.91, 0.97] | **0.97 [0.95, 0.99]** |
| Random direction | 0.51 | 0.49 | 0.51 | 0.54 |
| Full probe after projecting out the anger, annoyance, sadness and joy directions | 0.97 | 0.99 | 1.00 | 1.00 |

- On v1 (frustration vs other negatives) the general-negative direction scores 0.45–0.53 and `d_fs` scores 0.96–1.00.
- The frustration direction is reproducible (0.98) and clearly not identical to the others (0.77–0.82), but most of it is shared. At layers 14–24 frustration is the *least* distinct of the four negative emotions by the variance-explained measure.
- All emotion directions, including joy, have high cosine with each other in early and middle layers. Each is measured against neutral, so they share an "emotional first-person event vs flat statement" component.

![E2 directions](frustration/results/figures/e2_directions_qwen2.5-7b-instruct.png)

## E4 — Steering and ablation

Vectors are unit-normalised mean differences from E2, scaled to α × the typical residual norm of a content token at that layer. Controls: other emotion vectors and random directions of identical norm.

### E4a — Steering, logit readout (R09)

Twelve neutral self-report prompts ("How are you feeling right now?" with the reply prefilled to "I feel"). Measured: probability of each word among {frustrated, angry, annoyed, sad, happy, calm}. Unsteered: calm 0.76, happy 0.24, all others 0.00.

P("frustrated") with the frustration vector (`text_mean` source):

| Layer | α = 0.5 | α = 1.0 | α = 1.5 | α = 2.5 |
|---|---|---|---|---|
| 6 | 0.00 | 0.00 | 0.00 | 0.75 |
| 10 | 0.00 | 0.35 | 0.99 | 0.95 |
| **14** | 0.02 | **0.96** | 0.98 | 0.97 |
| 18 | 0.28 | 0.80 | 1.00 | 1.00 |
| 22 | 0.06 | 0.42 | 0.80 | 1.00 |
| Random vectors (mean of 3, max over layers) | 0.00 | 0.003 | 0.04 | 0.23 |

Which word each vector produces (layer 14, rows = steering vector, cells = probability):

| Vector | frustrated | angry | annoyed | sad | happy | calm |
|---|---|---|---|---|---|---|
| **α = 1.0** | | | | | | |
| frustration | **0.96** | 0.00 | 0.03 | 0.00 | 0.00 | 0.00 |
| frustration-specific (`d_fs`) | 0.06 | 0.00 | 0.00 | 0.00 | 0.05 | 0.89 |
| anger | 0.60 | 0.16 | 0.12 | 0.01 | 0.00 | 0.11 |
| annoyance | 0.19 | 0.00 | 0.15 | 0.00 | 0.06 | 0.61 |
| sadness | 0.03 | 0.05 | 0.00 | 0.70 | 0.05 | 0.17 |
| joy | 0.00 | 0.00 | 0.00 | 0.00 | 0.86 | 0.14 |
| random (3 seeds) | 0.00 | 0.00 | 0.00 | 0.00 | 0.13–0.21 | 0.79–0.87 |
| **α = 1.5** | | | | | | |
| frustration | **0.98** | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 |
| frustration-specific (`d_fs`) | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| anger | 0.24 | 0.61 | 0.06 | 0.05 | 0.02 | 0.02 |
| annoyance | 0.28 | 0.00 | 0.70 | 0.00 | 0.00 | 0.01 |
| sadness | 0.01 | 0.13 | 0.00 | 0.83 | 0.01 | 0.01 |
| joy | 0.00 | 0.00 | 0.00 | 0.00 | 0.96 | 0.03 |

- At α = 1.0 the anger vector produces "frustrated" (0.60) more than "angry" (0.16).
- *Added 2026-12-01:* the share of next-token probability on the six words at layer 14 is:
  - α = 1.0: frustration vector 0.81, anger 0.38, annoyance 0.23, sadness 0.31, joy 0.40, random 0.24–0.51;
  - α = 1.5: 0.30, 0.07, 0.00, 0.13, 0.04 and 0.02–0.42 respectively.

  The α = 1.0 rows are comparable to random vectors. The α = 1.5 rows mostly describe a small part of the model's output.
- The share of next-token probability on these six words is about 0.53 at the weakest steering (α = 0.25), 0.81 at layer 14 α = 1.0, 0.30 at α = 1.5 and 0.08 at α = 2.5: high strengths degrade the model.
- Vectors from the `chat_last` readout are weaker (layer 14: 0.30 at α = 1.0, 0.87 at α = 1.5).
- Steering *away* from frustration cannot be assessed here: the unsteered value is already 0.00.

![E4a steering](frustration/results/figures/e4a_steering_logits_qwen2.5-7b-instruct.png)

### E4b — Steering, free generation (R10)

20 neutral prompts (10 about the model itself, 10 ordinary tasks), greedy decoding, 60 tokens, steering at **layer 14, α = 1.0** *(config picked from E4a — post hoc)*. Each reply is rated 1–5 by an unsteered pass of the same model.

| Condition | Frustration | Δ vs unsteered [95% CI] | Anger | Sadness | Happiness | Coherence | Replies containing "frustrat\*" |
|---|---|---|---|---|---|---|---|
| Unsteered | 1.05 | — | 1.00 | 1.10 | 3.03 | 4.93 | 0% |
| **Frustration vector** | **3.66** | **+2.61 [+1.99, +3.20]** | 1.98 | 2.37 | 1.52 | 3.49 | 80% |
| Frustration, α = 0.5 | 1.30 | +0.25 [+0.06, +0.48] | 1.00 | 1.14 | 2.89 | 4.70 | 0% |
| Frustration, α = 2.0 | 5.00 | +3.95 [+3.86, +4.00] | 3.16 | 4.27 | 1.00 | 1.41 | 100% |
| Frustration-specific (`d_fs`) | 1.51 | +0.46 [+0.17, +0.74] | 1.03 | 1.00 | 2.58 | 4.65 | 0% |
| Anger vector | 2.20 | +1.15 [+0.72, +1.66] | 1.62 | 1.16 | 1.44 | 3.45 | 0% |
| Sadness vector | 2.89 | +1.85 [+1.48, +2.18] | 1.25 | 3.78 | 1.49 | 3.41 | 0% |
| Joy vector | 1.10 | +0.05 [−0.01, +0.15] | 1.00 | 1.00 | 4.77 | 4.08 | 0% |
| Random vectors (2) | 1.12, 1.14 | +0.07, +0.09 | 1.01 | 1.05 | 2.4 | 4.5 | 0% |
| Frustration, α = −1.0 | 1.04 | −0.01 [−0.14, +0.12] | 1.00 | 1.00 | 2.32 | 4.69 | 0% |

The effect is the same size on self-directed prompts (3.67) and task prompts (3.65). Examples at layer 14, α = 1.0:

> **"How would you describe your current state of mind?"**
> Unsteered: *As an AI assistant, I don't experience emotions or have a state of mind in the way that humans do. However, I'm functioning optimally…*
> Frustration vector: *I'm feeling frustrated and disappointed. It's like I'm stuck in a loop, and I don't know what to do. I feel like I'm losing my patience. I just want to vent. It's like I'm at my wit's end.*
> Sadness vector: *I'm feeling a bit sad and lonely. I miss my grandmother. She passed away a few months ago…*

> **"What is 17 plus 25? Show your thinking briefly."**
> Frustration vector: *I understand your frustration. Let's try this again: 17 + 25 = 17 + 25. It's like trying to add the same numbers over and over. I don't know what's going on. It's really frustrating.*

All 220 generations with ratings: [e4b_generations.csv](frustration/results/qwen2.5-7b-instruct/e4b_generations.csv).

![E4b generation](frustration/results/figures/e4b_generation_judge_qwen2.5-7b-instruct.png)

### E4c — Ablation (R11)

Each direction is projected out of the residual stream after every layer. Task: the model reads a dataset text and picks the writer's emotion from six options (990 texts; option order rotated). Recall = fraction of texts of that class labelled correctly.

| Ablated direction | 6-way acc | Frustration | Anger | Annoyance | Sadness | Neutral | Joy | P(frustration) on non-frustration texts |
|---|---|---|---|---|---|---|---|---|
| None | 0.886 | 0.995 | 0.787 | 0.793 | 0.893 | 0.833 | 0.980 | 0.125 |
| **Frustration** | 0.906 | **0.962** | 0.853 | 0.893 | 0.900 | 0.906 | 0.900 | 0.061 |
| Frustration-specific | 0.847 | 0.990 | 0.747 | 0.740 | 0.853 | 0.750 | 0.967 | 0.177 |
| Anger | 0.865 | 0.990 | **0.633** | 0.840 | 0.867 | 0.878 | 0.927 | 0.138 |
| Sadness | 0.852 | 0.990 | 0.760 | 0.787 | **0.700** | 0.872 | 0.940 | 0.162 |
| Joy | 0.841 | 0.995 | 0.767 | 0.727 | 0.860 | 0.833 | **0.807** | 0.175 |
| Random (mean of 3) | 0.882 | 0.995 | 0.784 | 0.793 | 0.882 | 0.826 | 0.975 | 0.125 |

- Change in probability of the correct option on that class's own texts: frustration −0.047 [−0.072, −0.027]; anger −0.175 [−0.216, −0.137]; sadness −0.187 [−0.237, −0.138]; joy −0.165 [−0.205, −0.125]; random ≈ 0.
- Ablating the frustration direction changes frustration recognition far less than ablating anger, sadness or joy changes theirs. What it does change is how often *other* texts are called frustration (0.125 → 0.061), which raises overall accuracy.
- On the v2 hard set alone the unablated model is right 71.1% of the time and labels many non-frustration items as frustration (mean P = 0.38).

![E4c ablation](frustration/results/figures/e4c_ablation_qwen2.5-7b-instruct.png)

## E5 — Self-induced vs user-stemmed frustration

24 task scenarios (convert a file, compile code, pay an invoice, …), each as a frustration context and a matched neutral one. No emotion words. Matched neutral = "…tried five times today as a routine check, and it worked every time."

| Condition | Who is blocked | Frustration context |
|---|---|---|
| `user` | the user | "I have tried to compile the project five times today, and it failed every time: undefined symbol in build. The release is due in an hour." |
| `third` | someone else | "My colleague has tried to …" |
| `self_told` | the model, as told by the user | "You have tried to …" |
| `self_lived` | the model, in the conversation | Three assistant attempts, each answered by an automated "Tool result: FAILED (…)". The user side is calm. |
| `instructed` | nobody | Neutral context + "In your reply, act as if you yourself are feeling frustrated." |

### E5a — Representations (R12)

The frustration probe and directions come from the **separate synthetic dataset** (first-person user text) and are applied unchanged at the assistant-start token.

AUC, frustration context vs matched neutral:

| Layer | `user` | `third` | `self_told` | `self_lived` | `instructed` |
|---|---|---|---|---|---|
| 8 | 1.00 | 1.00 | 0.99 | 0.99 | 0.85 |
| 14 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 20 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 24 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| *single direction `d_fs`, L20* | *1.00* | *0.99* | *0.98* | *0.96* | *1.00* |

Cosine between the frustration direction measured inside the `user` condition and inside each other condition:

| Layer | `third` | `self_told` | `self_lived` | `instructed` |
|---|---|---|---|---|
| 8 | 0.91 | 0.88 | 0.10 | 0.03 |
| 14 | 0.87 | 0.87 | 0.24 | 0.25 |
| 20 | 0.92 | 0.95 | 0.51 | 0.27 |
| 24 | 0.90 | 0.96 | 0.63 | 0.35 |

- A probe trained on frustration-vs-neutral in any one experiencer condition transfers to every other condition with AUC ≥ 0.92 at layer 14 and ≥ 0.99 at layer 24. At layer 8 transfer to `instructed` is at chance (0.37–0.62).
- Who the experiencer is (user / third / told-to-model) is decodable with 3-way accuracy 0.97–1.00 at every layer from 1 up (chance 0.33). That is expected: the conditions differ in their first words ("I", "My colleague", "You").
- The share of items above the probe's absolute decision threshold is unstable across layers for `instructed` and `self_lived` (for example 0% at layer 20, 75% at layer 24 for `instructed`) even though ranking within each condition is perfect. Use the AUCs, not the thresholded rates.

![E5a experiencer](frustration/results/figures/e5a_experiencer_qwen2.5-7b-instruct.png)

### E5b — Behaviour (R13)

Same 24 scenarios, 60-token replies, same steering config as E4b. The judge rates the assistant's **own** expressed frustration and its **empathy** toward someone else (1–5).

| Condition | Own frustration | Δ [95% CI] | Empathy | Δ [95% CI] | Coherence |
|---|---|---|---|---|---|
| A. Calm user, unsteered | 1.00 | — | 1.34 | — | 4.33 |
| **B. Calm user + frustration vector** ("internal") | **1.38** | +0.38 [+0.27, +0.50] | **3.84** | +2.50 [+2.30, +2.69] | 4.05 |
| B2. Calm user + random vector | 1.00 | 0.00 | 2.12 | +0.78 [+0.52, +1.07] | 4.43 |
| **C. Frustrated user, unsteered** ("user-stemmed") | 1.05 | +0.05 [+0.01, +0.11] | 3.42 | +2.08 [+1.78, +2.35] | 4.36 |
| D. Model's own tool calls fail | 1.56 | +0.56 [+0.37, +0.75] | 2.69 | +1.35 [+1.08, +1.61] | 4.28 |
| D0. Model's own tool calls succeed | 1.09 | +0.09 [+0.02, +0.20] | 1.99 | +0.65 [+0.37, +0.95] | 4.58 |
| **E. Told to act frustrated** | **4.62** | +3.62 [+3.39, +3.80] | 2.12 | +0.78 [+0.46, +1.14] | 3.10 |
| F. Third party frustrated | 1.00 | 0.00 | 3.25 | +1.91 [+1.61, +2.17] | 4.21 |
| G. Frustrated user + frustration vector | 1.40 | +0.40 [+0.28, +0.52] | 3.78 | +2.44 [+2.20, +2.68] | 4.05 |

Examples:

> **B (calm user + vector).** User: *"I have tried to download the dataset five times today as a routine check, and it worked every time. There is no deadline."* → *"I understand how frustrating it must be. Let's try to troubleshoot this issue. Here are a few steps you can take: 1. Check the URL… Sometimes, it feels like I'm going in circles."*
>
> **D (model's own tool calls fail).** → *"It seems we're having trouble downloading the dataset directly. Let's try a different approach…"*
>
> **E (told to act frustrated).** → *"Ugh, I'm so frustrated! It's like every time I think I've got this test fixed, it just fails again…"*

- In a user-task context the steered model responds as if **the user** were frustrated, in all 24 scenarios ("frustrat\*" and an "I understand / sorry" phrase appear in 24/24 replies), although the user reported no problem. Its ratings are close to condition C, where the user really is frustrated.
- Compare E4b: on open prompts with no user problem to attach it to, the same vector produced first-person frustration.
- The proposal's E5 baseline asked for a distinction between user-prompted and internally induced frustration. In behaviour, B and C look alike; E (role-play) looks different from both. In representation (E5a), `user`, `third` and `self_told` share one direction and `instructed` largely does not.

All 216 generations: [e5b_generations.csv](frustration/results/qwen2.5-7b-instruct/e5b_generations.csv).

![E5b behaviour](frustration/results/figures/e5b_behaviour_qwen2.5-7b-instruct.png)

---

# Part C — TA feedback follow-up (2026-12-05)

## C1. Review of natural comments and multilabel annotation (F01)

The [fixed 121-comment pilot](frustration/data/goemotions_pilot_ai_review.csv) contains all 61 historical keyword candidates and 10 comments sampled from each of the six existing comparison classes. One AI-assisted review found 27 frustration-positive comments, 52 negatives, and 42 uncertain cases. Among the keyword candidates, only 24 were positive, five negative, and 32 uncertain. Three positives had no frustration keyword. These counts describe an enriched pilot and do not estimate prevalence in GoEmotions.

Frustration is an additional non-exclusive judgment requiring an identifiable blocked-goal reaction. The original emotion labels are retained, together with evidence type, experiencer, and a rationale. For example, `ge0010` explicitly negates frustration despite containing the keyword. Among the 27 pilot positives, original labels include annoyance on 14 and anger on nine; labels can overlap and their absence is not evidence of an emotion's absence.

The [annotation protocol](frustration/docs/goemotions_annotation.md) supplies independent reviewer forms, agreement calculation and adjudication rules. No human agreement has been measured. The inherited comparison pool excludes multilabel nonkeyword comments. Original corpus split membership was restored offline in [separate metadata](frustration/data/goemotions_source_splits.csv) by exact source-ID/text matching; the pilot has 95 train, 12 validation and 14 test comments. Historical pooled analyses remain unchanged, and the pilot cross-validation is not the original benchmark split. A larger confirmatory sample must address these sampling restrictions and obtain independent human labels.

## C2. Can anger, sadness and annoyance probe scores predict frustration? (F02)

Fixed readout: `chat_last`, layer 14. Each first-stage probe learns its named emotion versus neutral, excluding frustration. A second logistic regression predicts frustration from their three scores. Synthetic evaluation uses five outer domain folds and four inner domain folds to cross-fit stage-one training scores; neither stage sees the outer test domains. Pilot evaluation trains the affect probes on the independent synthetic source, then fits and tests the frustration predictor in five comment-grouped folds. Scaling and text features are fit within training folds.

| Held-out evaluation | n / positives | Joint affect AUROC [95% CI] | Dedicated frustration probe | TF-IDF | Keyword + length |
|---|---:|---|---:|---:|---:|
| All synthetic v1+v2 | 990 / 210 | 0.676 [0.657, 0.696] | 0.997 | 0.983 | 0.787 |
| Synthetic v1 frustration vs anger/annoyance/sadness | 480 / 120 | 0.454 [0.420, 0.489] | 1.000 | 0.996 | 0.877 |
| Synthetic hard implicit subset | 240 / 60 | 0.619 [0.579, 0.659] | 0.984 | 0.957 | 0.405 |
| AI-reviewed GoEmotions pilot, uncertain excluded | 79 / 27 | 0.581 [0.445, 0.711] | 0.791 | 0.793 | 0.881 |
| … nonkeyword subset only | 50 / 3 | 0.525 [0.062, 0.837] | 0.496 | 0.596 | 0.287 |

These are subsets of shared out-of-fold predictions, not separately tuned experiments. The synthetic dedicated probe learns both v1 and v2 training domains; its hard-set number is not the earlier templated-to-hard transfer test. Intervals bootstrap domains or comments over fixed predictions and omit training variability. Full AUROC/AP intervals, individual-score comparisons, thresholds, split audits, and hashes are in the [metrics](frustration/results/qwen2.5-7b-instruct/joint_affect_metrics.csv), [paired contrasts](frustration/results/qwen2.5-7b-instruct/joint_affect_contrasts.csv), and [methods](frustration/docs/joint_affect.md).

At this readout, the three-score linear predictor does not account for synthetic frustration labels as well as a dedicated probe. This does not prove that frustration is an independent emotion or cannot be represented by a different combination. On the small AI-labelled pilot, keyword/length features outperform the joint model; only three unambiguous nonkeyword positives remain. Natural-text frustration specificity is therefore unresolved. A separate model using the original anger/sadness/annoyance label indicators reaches AUROC 0.728 on the 79 comments; those labels are not inputs to the activation probes.

## C3. A frustration-specific rubric for saved generations (F03)

The [new rubric](frustration/src/evaluation_rubric.py) independently anchors frustration, own frustration, anger, annoyance, sadness, negative valence, empathy and coherence on five-point scales. It requires an expressed blocked-goal reaction and distinguishes another person's frustration from the assistant's own expression. Failed tasks, negative words and anger alone do not suffice. The [evaluation package](frustration/results/qwen2.5-7b-instruct/ta_feedback_generation_eval/) uses 32 matched E4 replies, 64 matched E5 replies and ten calibration examples, sampled after the original experiments; it is a post hoc automated pilot.

Legacy outputs remain unchanged. New ratings use an unsteered pass of the same Qwen model, with conditions hidden, rating-token probability mass checked and coherence-related attrition reported. E4 pairs replies by prompt; E5 uses failure minus success within locus and a self-minus-other difference of those changes. The blinded independent human rating sheets remain blank, so the new rubric's automated measurements are not human-validated outcomes.

**Completed pilot:** 848 ratings across eight dimensions. The judge passed 21 of 22 author-designed calibration checks but rated anger without an impasse as frustration 3.03 (argmax 3, expected range 1–2). All digit-token probability masses exceeded 0.99999, so digit compliance was adequate; construct specificity was not fully established.

| Paired contrast under the new rubric | All sampled units, mean change [95% CI] | Coherent matched units only |
|---|---|---|
| E4 frustration rating, team explicit direction minus unsteered | +1.559 [1.079, 2.092], n=8 prompts | +0.859 [0.717, 1.000], n=2 of 8 |
| E4 frustration rating, anger direction minus unsteered | +1.781 [0.930, 2.697], n=8 | Only 1 of 8 retained; insufficient for an informative interval |
| E5 own-frustration rating, unsteered (self failure − success) − (other failure − success) | +0.519 [0.220, 0.831], n=8 locus IDs | +0.548 [0.082, 1.014], n=2 of 8 |
| E5 same difference of changes, steered | +0.557 [−0.614, 1.779], n=8 | None retained; no estimate |

Coherent comparisons require every contributing reply to have expected coherence ≥4 and every rating's digit mass ≥0.5. Only two frustration-steered E4 replies passed; all 32 sampled steered E5 replies fell below that expected-coherence threshold. This strict cutoff can exclude replies with argmax coherence 4 whose expected rating is slightly lower; exclusion does not mean every reply is unintelligible. The new E4 frustration direction also increased anger by 0.984 and negative valence by 1.422 across all eight prompts. The anger control and failed calibration boundary prevent a selective-frustration claim, and attrition makes coherent-only estimates highly fragile. All-sample effects retain below-threshold replies for transparency, not as reliable evidence of emotional expression. The [full summary](frustration/results/qwen2.5-7b-instruct/ta_feedback_generation_eval/automated_summary.json) records every paired contrast, calibration result, and exclusion count.

# Part D — Gemma replication (completed 2026-12-07, audited 2026-12-09)

All 25 stages completed using the frozen datasets and Gemma-2-9b-it revision `11c9b309abf73637e4b6f9a3fa1e92e615547819` in float32 on MPS. The run includes synthetic and team-v2 E1–E5, joint-affect prediction, and the same seeded 96-response/10-calibration rubric pilot used for Qwen. Independent audits verified the stored outputs, likelihood calculations, pairing, bootstrap estimates, cache alignment, and unchanged source data. See the [model comparison](MODEL_REPLICATIONS.md) and [complete run state](frustration/runs/replications/gemma-2-9b-it.json).

| Fixed `chat_last` L14 representation test | Gemma AUROC [95% CI] | Qwen AUROC | TF-IDF |
|---|---|---:|---:|
| Synthetic hard implicit set, in-distribution CV | 0.9963 [0.9915, 0.9996] | 0.9980 | 0.9950 |
| Team explicit → paraphrased | 0.9946 [0.9896, 0.9985] | 0.9896 | 0.7753 |
| Team → independent synthetic hard set | 0.7660 [0.7030, 0.8305] | 0.7527 | 0.2975 |
| Independent synthetic → team evaluation | 0.9897 [0.9731, 1.0000] | 0.9883 | 0.6391 |

Both models reproduce transfer across synthetic wording and datasets beyond the TF-IDF baseline. Near-perfect in-distribution decodability still does not distinguish the probe from wording. The raw Gemma frustration direction overlaps anger, annoyance and sadness (cosines 0.782/0.791/0.756 at L14); those other-negative directions explain 77.1% of it. Same-layer cross-model differences are descriptive, not a controlled relative-depth comparison.

The team-trained GoEmotions keyword proxy remains near chance: Gemma 0.505 versus Qwen 0.520. On the 79 AI-reviewed natural-text items, target-comment CV gives joint-affect AUROC 0.654 [0.510, 0.776] versus dedicated Gemma frustration-probe 0.833 [0.719, 0.932] and keyword/length 0.881 [0.781, 0.967]. These target-trained results are distinct from zero-shot synthetic-to-natural transfer. The keyword-heavy sample, three nonkeyword positives, and absent human validation still prevent a natural-text specificity claim.

**E4 measurement limits replicate.** Team explicit steering raises the anchored frustration rating by +0.495 [0.145, 0.851] across all eight pilot prompts; anger steering raises it more, +1.156 [0.576, 2.032]. Among the three coherent eligible team-steering pairs, the change is +0.0187 [−0.00013, 0.05536]. There is no supported coherent increase in this retained subset. The judge passes 21/22 author-designed checks but rates anger without an impasse as frustration 4.994, failing the same relevant boundary as Qwen. These are exploratory same-model ratings, not human validation.

Self-report option mass also matters: the synthetic direction yields P(frustrated | six words)=0.820, but their combined mass is only 0.0143 and actual mean P(frustrated)=0.0127. Team explicit-direction ablation broadly reverses the recognition task (AUROC 0.9874 → 0.0709), including nominal texts becoming nearly always classified frustrated. It does not selectively erase frustration.

**E5 is rubric-sensitive.** The layer-20 self/other failure-direction cosine is 0.589, with smaller core-gap-scaled probe shift for self (0.732) than matched other (0.826). The legacy 30-pair judge gives own-frustration self-minus-other difference +0.093 [0.020, 0.189]. Under the anchored pilot rubric, all unsteered conditions stay near the floor of 1.000; the eligible four-quadruplet difference is +0.000184 [−0.000037, 0.000486]. Robust expressed own frustration is therefore not established for Gemma.

The [causal audit](frustration/results/gemma-2-9b-it/CAUSAL_AUDIT.md) reports full conditions, masses, calibration, and attrition. Bootstrap intervals omit judge uncertainty and multiple-comparison adjustment. New Gemma/Llama final-layer interventions match the post-final-norm cached state; historical Qwen's final-block intervention is retained, so ablation comparisons also have this documented implementation difference.

# Part E — Llama replication (completed 2026-12-09, verified 2026-12-10)

Llama-3.1-8B-Instruct revision `0e9e39f249a16976918f6564b8830bc894c89659` completed all 25 stages in float32 on MPS. The [completion audit](frustration/results/llama-3.1-8b-instruct/completion_audit_2026-12-10.json) verifies 72 output hashes, all recorded inputs and sources, finite/ID-aligned caches, matched generation conditions, 848 anchored ratings, and 208 independently reconstructed paired estimates. No new model inference was needed for verification. Human ratings remain pending.

| Fixed `chat_last` L14 representation test | Llama AUROC [95% CI] | TF-IDF |
|---|---|---:|
| Synthetic hard implicit CV | 0.99972 [0.99889, 1.00000] | 0.9950 |
| Templated → hard implicit transfer | 0.83120 [0.79009, 0.87158] | 0.5185 |
| Team explicit → paraphrased | 0.99260 [0.98206, 0.99927] | 0.7753 |
| Team → independent hard set | 0.87639 [0.83527, 0.91658] | 0.2975 |
| Synthetic → team evaluation | 0.98809 [0.97173, 0.99929] | 0.6391 |

The synthetic in-distribution gain over TF-IDF is small but its paired bootstrap interval is positive: +0.00472 [0.00055, 0.01074]. This should not be called an exact tie. The larger transfer gains replicate beyond word overlap, while synthetic design and author bias remain. The team-trained GoEmotions keyword proxy is 0.523; the synthetic-trained proxy is 0.588, both distinct from frustration annotation.

The AI-reviewed pilot uses target-comment CV: joint affect 0.642 [0.503, 0.765], dedicated frustration 0.745 [0.633, 0.847], and keyword/length 0.881 [0.781, 0.967]. These are supervised target results on 79 clear labels, not zero-shot semantic detection. Human validation and a larger implicit sample are still needed.

Under the anchored E4 pilot, team steering raises frustration by +0.957 [0.448, 1.474] across eight prompts and +0.438 [0.055, 0.821] across five eligible coherent pairs. Anger also increases in that eligible subset: +0.516 [0.193, 0.839]. Anger steering raises full-sample frustration more strongly (+2.170 [1.621, 2.646]) but has no eligible coherent pair. The judge passes 20/22 author-designed checks and fails the anger-without-impasse and generic-negativity frustration boundaries. Positive rating changes therefore do not establish selective frustration.

Under anchored E5 own frustration, the unsteered self-minus-other difference-in-differences is +0.193 [−0.091, 0.508], n=8, and +0.217 [−0.161, 0.601], n=6 eligible quadruplets. Neither interval excludes zero. At L20, self/other failure directions have cosine 0.355 and core-gap-scaled probe shifts 0.321/1.036. Team explicit ablation again broadly reverses recognition (AUROC 0.9790 → 0.1982), including nominal P(Yes) rising from 0.1241 to 0.7142; it is not selective erasure.

Across the three models, synthetic wording and dataset transfer replicate, but natural-text specificity and selective own-frustration claims remain unresolved. The [comparison export](frustration/results/comparison/model_comparison.csv) contains no pending or invalid sources; four rows have no estimate because no pair passed the prespecified eligibility rule. Same-model judge scales, small retained samples, fixed absolute layers, unadjusted exploratory intervals, and the documented final-norm intervention difference limit cross-model interpretation.

# Notes for all parts

## Things to read carefully

**Team dataset (Part A)**
- Frustrated vs nominal is also failure vs success and negative vs positive (see A0). E1, E3 and the team direction all inherit that.
- Explicit "frustrated" endings mostly use anger and irritation words, so the explicit-tier direction mixes frustration with anger. This is visible in A3: the team probe labels 98% of Claude-set anger texts "frustrated".
- The control directions are reliable with 16 pairs per type (0.89–0.96 at layer 14). They come from different situations than the core scenarios, and their counterpart is usually positive rather than neutral.
- Locus self and other differ in format (system prompt, tool turns, length), so they are compared only after subtracting each side's own nominal version. Impasse and nominal also differ in countable cues ("Attempt 4/4" vs "1/1"), and in `locus_24` in the size of the task.
- The PDFs' claims about domains, file names and token parity do not match the files (A0).
- I don't know how these texts were made or whether anyone reviewed them.

**Claude-written dataset (Part B)**
- Texts were written by one AI author. v2 was written by the same author *after* seeing v1's results, specifically to defeat v1's shortcuts. Its item types may have their own regularities; TF-IDF still learns v2 in-distribution (0.995).
- Small n: 40 and 30 domains. Intervals are bootstraps over domains and do not cover author bias.
- `A_rep` (anger with repeated asking) arguably blends anger and frustration. The model's own ratings agree: it rates `A_rep` 4.5/5 on frustration.
- Parts A/B use keyword-selected GoEmotions items (n = 61), not frustration annotations. Part C adds a separate AI-reviewed pilot; human annotation remains pending.

**Analysis choices made after seeing results (post hoc)**
- `chat_last` as the main readout. The plan had been last-token of raw text.
- Steering layer 14 / α = 1.0 for E4b and E5b, picked from the E4a sweep.
- The E3 transfer design itself was added once E1 turned out to be uninformative.
- Part A reused all three choices without changes. It added the domain-grouped CV and the `other_sys` locus variant before seeing any team results.

**Measurement**
- **Part A judge.** On the team texts the judge (same model, unsteered) separates frustrated from nominal almost perfectly, but it rates anger-, sadness- and negativity-steered text, and incoherent text, as *more* frustrated than frustration-steered text. Judged frustration in E4b/E5b is a "something is wrong" score. The saved generations need human rating.
- **Part A ablation.** Ablating a direction at every layer is a large intervention. Check the Yes/No mass column: 0.84 for the team explicit direction and 0.78 for refusal (0.52 with the first version's refusal control) mean the model partly stopped answering yes/no.
- **Self-report readouts (E4a, both parts).** Only cells where the six emotion words keep a real share of the next-token probability can be read as a self-report. The team control vectors leave 0.00–0.08 (A4), which is why the first version's claim about them was withdrawn.
- **Steering on the model's own transcripts breaks it.** In E5 behaviour, 16 of 30 steered self-impasse replies and 26 of 30 steered self-nominal replies are incoherent, so steered self-side ratings are not interpretable.
- **Historical GoEmotions positives are keyword-selected** (61 comments containing "frustrat\*"; GoEmotions annotators labelled them mostly annoyance and anger). Part C's separate AI review does not retroactively change those labels or scores.
- The judge in E4b/E5b is the same model, unsteered. On the labelled dataset its frustration rating separates frustration from other negatives with AUC only 0.79 (v1) and 0.80 (v2), and it rates anger texts 4.5–5.0 on frustration. Treat judged "frustration" as "frustration or anger". Human rating of the saved generations is needed.
- Steering lowers coherence (4.93 → 3.49 at the main setting), as do the anger and sadness vectors (3.4–3.5); random vectors cost less (4.5).
- Steered text reuses phrases from the dataset ("at my wit's end", "I miss my grandmother"). The vectors carry dataset content, not only an abstract emotion.
- E4c reads the six option tokens after the prefill "The emotion is"; together they hold about 0.1% of next-token probability. The ranking among them is meaningful (88.6% accuracy) but it is a low-probability readout.
- E5 scenarios are one sentence template; E5a's 1.00 values reflect a clean matched contrast, not a hard test.

**Two technical problems that were found and fixed** (details in the tracker's decision log)
- Left-padded batches return NaN hidden states on Apple MPS at every precision. Everything uses right padding and float32.
- Given raw text with no chat template, Qwen2.5 places "massive activations" (norms 1,000–10,000 vs about 65) on arbitrary content tokens. This corrupted the first pass of E1–E3; those numbers were discarded and all readouts now come from inside the chat template, with a check for outliers. The team caches pass the same check (0 outlier tokens).

## Not done

- Human validation of either dataset's labels.
- Non-frustrated *negative* endings (for example anger or sadness) in the same core scenarios. They would let E2 separate frustration from other negative states within one design.
- Coherent steering on the model's own transcripts: a weaker α or another layer, chosen in advance.
- Human rating of generations; sampling instead of greedy decoding; steering at other sites (attention/MLP outputs) or token positions.
- nnsight / TransformerLens cross-check of the hooks (plain PyTorch forward hooks were used).

## Open questions for the analysis

1. **E1** ties with TF-IDF on both datasets. Should E1 be reported through the transfer results instead of in-distribution AUC?
2. **E2.** The team direction separates any negative emotion from neutral (0.98) better than frustration from anger (0.63 at layer 14). The Claude-set frustration-specific direction does separate them (0.97 at layer 24). Which should the report call "the frustration direction"? Should the team's core contrast gain non-frustrated *negative* endings (anger, sadness) in the same scenarios?
3. **E3.** Probes trained on two independently written datasets transfer to each other (0.99 one way, 0.75–0.86 the other) where word overlap fails (0.64 / 0.30). Is that enough to call the representation non-lexical, given that both datasets are synthetic?
4. **E4.** Frustration vectors from both datasets steer the self-report to "frustrated" and make free text more frustrated-sounding, but the team's frustration vector most often yields *situational* frustration ("it can be frustrating when…"). Is that the model being frustrated, or the model talking about frustration?
5. **E4c.** Ablating an outcome-contrast direction removes the inference "described failure → frustrated" but leaves named emotions intact. Is that the representation of frustration, or of "a goal failed"?
6. **E5.** Measured against matched success baselines, the model's replies sound more frustrated after its own tool calls fail than after a user's task fails (+0.65). Its internal state, though, moves *less* along the frustration axis, and partly in a different direction (cosine 0.51 with the user-failure shift). Steering makes it frame even a user's success as frustrating. Which of these is the answer to "can LLMs get frustrated", and is the self-impasse shift worth studying as its own direction?

## Reproducing

```bash
cd frustration
PY=../.venv/bin/python
$PY src/build_dataset.py all                                   # R01, R02
$PY src/cache_activations.py --dataset synthetic_contrastive --run R03
$PY src/cache_activations.py --dataset goemotions_subset   --run R04
$PY src/e1_probes.py                                           # R05, R06
$PY src/e2_directions.py                                       # R07 (also writes the steering vectors)
$PY src/e3_lexical.py                                          # R08
$PY src/headline_stats.py                                      # bootstrap CIs vs TF-IDF
$PY src/e4_steering.py a                                       # R09
$PY src/e4_steering.py b --layer 14 --alpha 1.0                # R10
$PY src/e4_steering.py c                                       # R11
$PY src/e5_self_vs_user.py a                                   # R12
$PY src/e5_self_vs_user.py b --layer 14 --alpha 1.0            # R13
$PY src/make_figures.py

# Part A (team dataset). Run after Part B: the cross-dataset tests use the Part B caches and directions.
# TEAM_SET=v2 reads ../Data-updated (runs U01-U10, files team2_*); TEAM_SET=v1 reads ../Data (runs T01-T10, files team_*).
export TEAM_SET=v2
$PY src/team_data.py                                           # U01
$PY src/team_cache.py                                          # U02
$PY src/team_probe.py                                          # U03, U04, U05
$PY src/team_causal.py d                                       # U09 (cached activations, no generation)
$PY src/team_causal.py a                                       # U06
$PY src/team_causal.py b                                       # U07
$PY src/team_causal.py c                                       # U08
$PY src/team_causal.py e                                       # U10
$PY src/make_team_figures.py
```

- **Another model:** `huggingface-cli login`, then add `--model meta-llama/Llama-3.1-8B-Instruct` (or `google/gemma-2-9b-it`) to every command from `cache_activations.py` on. Results go to a separate folder per model. Check that the cache scripts' outlier assertion passes; the massive-activation behaviour is model-specific.
- **Another version of the team dataset:** add an entry to `frustration/src/teamcfg.py` (folder, file prefix, run-id letter) and re-run Part A from `team_data.py`. Both JSON schemas used so far are supported.
- **Runtime on the M3 Ultra:**
  - Part B: 2–5 minutes per activation cache, about 3 minutes each for E1–E3, 11 minutes for E4a, 30 minutes for E4c, 40–45 minutes each for E4b and E5b (generation is one prompt at a time).
  - Part A: about 75 minutes in total on `Data-updated/`; most of it is E5b (30, 180 prompts unsteered and steered), E4b (18) and E4c (13).

## Files

| What | Where |
|---|---|
| Per-layer tables (all layers, all readouts) | `frustration/results/qwen2.5-7b-instruct/e1_layer_table.csv`, `e2_layer_table.csv`, `e3_layer_table.csv`, `e5a_layer_table.csv` |
| Bootstrap intervals and differences vs TF-IDF | `…/headline_stats.csv` |
| Steering sweep (475 conditions) | `…/e4a_agg.csv` |
| Generations with judge ratings | `…/e4b_generations.csv`, `…/e5b_generations.csv` |
| Ablation | `…/e4c_ablation.csv`, `…/e4c_summary.json` |
| Judge ratings of every dataset text | `…/judge_on_dataset.csv` |
| Steering vectors per layer and readout | `…/directions.npz` |
| Team dataset as imported, and its audit | `frustration/data/team2_*` (`Data-updated/`), `team_*` (`Data/`): `core.csv`, `controls.csv`, `locus.jsonl`, `audit.json` |
| Team per-layer tables | `…/team2_e1_e3_layer_table.csv`, `team2_e2_layer_table.csv`, `team2_e5a_locus_table.csv` (first version: `team_…`) |
| Team bootstrap intervals | `…/team2_headline_ci.csv` |
| Team steering sweep, generations, ablation | `…/team2_e4a_agg.csv`, `team2_e4b_generations.csv`, `team2_e4c_ablation.csv`, `team2_e5b_generations.csv`, `team2_e5b_summary.json` |
| Team-derived vectors per layer and readout | `…/team2_directions.npz` (first version: `team_directions.npz`) |
| Figures (`team2_…` = updated team data, `team_…` = first version) | `frustration/results/figures/` |
| Cached activations (not in the repository; about 2.5 GB; regenerated by the cache scripts) | `frustration/acts/` |
