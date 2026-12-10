# Can LLMs Get Frustrated?

CMSC723 course project — Alexei Chen, Ishan Agrahar, Bryan Wang, Semih Akkoc.

Do large language models have an internal representation of **frustration** that is distinct from related negative emotions such as anger, annoyance and sadness, and is it about the situation rather than the words used to describe it? Following the plan in the [project proposal](CMSC723_Project_Proposal.pdf), we:

1. build contrastive datasets (frustrated vs. matched non-frustrated text);
2. fit per-layer linear probes on the residual stream (**E1**);
3. compare the frustration direction with anger, sadness and general negative valence (**E2**);
4. test whether probes survive rewording, paraphrase and implicit descriptions (**E3**);
5. steer the model along the direction and ablate it (**E4**);
6. compare the model's own impasse (its tool calls fail) with a user's impasse (**E5**).

Completed results cover **Qwen2.5-7B-Instruct, Gemma-2-9b-it, and Llama-3.1-8B-Instruct**. Both new models finished all 25 replication stages; completion was verified on December 10, 2026. See [additional model experiments](MODEL_REPLICATIONS.md) for comparisons, confidence intervals, and compatibility details. Independent human validation remains pending.

**Interpretation:** these experiments study representations and expressed language. They do not establish that a model experiences an emotion. The team's core contrast also varies task outcome and valence, so high probe accuracy alone cannot identify a frustration-specific representation.

## Where to look

| | |
|---|---|
| [**results.md**](results.md) | All results, with tables, figures, caveats and open questions for the analysis |
| [**experiment_tracker.md**](experiment_tracker.md) | Every run: configuration, outcome, and a log of decisions and problems |
| [**TA_FEEDBACK_RESPONSE.md**](TA_FEEDBACK_RESPONSE.md) | Review against the TA comments, annotation decisions, evaluation rubric, follow-up experiments, and remaining human validation |
| [**MODEL_REPLICATIONS.md**](MODEL_REPLICATIONS.md) | Completed Gemma/Llama results, three-model comparisons, and reproduction commands |
| [frustration/results/figures/](frustration/results/figures/) | All figures |
| [CMSC723_Project_Proposal.pdf](CMSC723_Project_Proposal.pdf) | The proposal |

## Findings so far (Qwen2.5-7B-Instruct)

Details, intervals and caveats are in [results.md](results.md). Two datasets were used: the team's (`Data-updated/`) and an independently written one (Claude-written set). "L14" means layer 14.

- **E1.** Frustration is linearly decodable from layer 1 (AUC ≈ 1.00), but a bag-of-words baseline does as well, so decodability alone shows little.
- **E3.** Probes transfer across synthetic wording and datasets.
  - A probe trained on the team data transfers to the other dataset (0.75–0.86), and the reverse transfer reaches 0.99. Bag-of-words gets 0.30 and 0.64.
  - On real Reddit comments (GoEmotions), the probe does not separate "frustrat\*" comments from other negative comments (0.52).
- **E2.** Frustration overlaps with other negative states.
  - The team frustration direction has cosine 0.37–0.53 with anger, sadness and negative-valence controls, and about 0 with refusal.
  - A probe trained on the team data labels 98% of anger texts "frustrated".
  - A frustration-specific direction learned from the Claude-written set does separate frustration from anger, annoyance and sadness (0.97).
- **E4.** Steering along the frustration direction (L14) moves the model's conditional self-report toward "frustrated" (P = 0.98 among six options) and raises a legacy judge's broad frustration score. That judge also rates anger highly, so the score does not establish frustration specificity. Ablating the direction reduces the inference of frustration from *described* failures, while texts that name the emotion are largely unaffected.
- **E5.** Against matched success baselines, the legacy judge rates replies higher on own frustration when *the model's own* tool calls fail than when a user's task fails. Internally, its own failure moves less along the frustration axis, and partly in a different direction. These behavioural scores share E4's measurement limitation.

## Repository layout

```
Data/                         team dataset, first version (100 core scenarios, 16 affect controls, 12 locus pairs)
Data-updated/                 team dataset, extended version (same core; 64 affect controls; 30 locus quadruplets)
frustration/
  data/                       datasets in the pipeline's format (imported team data, Claude-written set, GoEmotions subset)
  src/                        all code (see the table below)
  results/qwen2.5-7b-instruct/  per-layer tables (.csv), summaries (.json), steering vectors (.npz), generations
  results/figures/            figures used in results.md
  runs/events.jsonl           machine-readable run log; experiment_tracker.md is rendered from it
results.md                    write-up of all results
experiment_tracker.md         run tracker (auto-generated by frustration/src/tracker.py)
requirements.txt
```

| Script | What it does | Tracker runs |
|---|---|---|
| `build_dataset.py` | builds the Claude-written contrastive set and the GoEmotions subset | R01, R02 |
| `cache_activations.py` | caches residual-stream activations at every layer | R03, R04 |
| `e1_probes.py`, `e2_directions.py`, `e3_lexical.py`, `headline_stats.py` | E1–E3 on the Claude-written set | R05–R08 |
| `e4_steering.py`, `e5_self_vs_user.py` | E4 and E5 on the Claude-written set | R09–R13 |
| `team_data.py`, `team_cache.py` | import, audit and cache the team dataset | T01–T02 / U01–U02 |
| `team_probe.py` | E1, E3 (incl. cross-dataset and GoEmotions) and E2 on the team dataset | T03–T05 / U03–U05 |
| `team_causal.py` | E4 steering/ablation and E5 locus analyses on the team dataset | T06–T10 / U06–U10 |
| `make_figures.py`, `make_team_figures.py` | figures | — |
| `common.py`, `probing.py`, `teamcfg.py`, `tracker.py` | shared helpers, dataset-version switch, run tracker | — |
| `goemotions_annotation.py` | fixed natural-text pilot, separate frustration annotations, and independent review forms | F01 |
| `joint_affect.py` | held-out prediction of frustration from anger, sadness, and annoyance probe scores | F02 |
| `evaluation_rubric.py`, `evaluate_generations.py` | anchored E4/E5 rubric and separate saved-response evaluation pilot | F03 |

## Setup

Tested with Python 3.9.6 on macOS with an Apple M3 Ultra (96 GB), using PyTorch's MPS backend in float32. The model needs about 31 GB of memory in float32. The code picks CUDA automatically if it is available, but it has only been run on MPS.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads Qwen2.5-7B-Instruct from HuggingFace (about 15 GB) into `~/.cache/huggingface`.

## Reproducing the results

Run from the `frustration/` folder. Each script logs its run to `runs/events.jsonl` and re-renders `../experiment_tracker.md`.

```bash
cd frustration
PY=../.venv/bin/python

# Part B: Claude-written dataset (also needed by the cross-dataset tests in the team runs)
$PY src/build_dataset.py all
$PY src/cache_activations.py --dataset synthetic_contrastive --run R03
$PY src/cache_activations.py --dataset goemotions_subset   --run R04
$PY src/e1_probes.py && $PY src/e2_directions.py && $PY src/e3_lexical.py && $PY src/headline_stats.py
$PY src/e4_steering.py a && $PY src/e4_steering.py b --layer 14 --alpha 1.0 && $PY src/e4_steering.py c
$PY src/e5_self_vs_user.py a && $PY src/e5_self_vs_user.py b --layer 14 --alpha 1.0
$PY src/make_figures.py

# Team dataset. TEAM_SET=v1 reads Data/, TEAM_SET=v2 reads Data-updated/; outputs are kept apart (team_* vs team2_*).
export TEAM_SET=v2
$PY src/team_data.py && $PY src/team_cache.py && $PY src/team_probe.py
$PY src/team_causal.py d          # E5 representations (no generation)
$PY src/team_causal.py a          # E4a steering, self-report
$PY src/team_causal.py b          # E4b steering, free generation
$PY src/team_causal.py c          # E4c ablation
$PY src/team_causal.py e          # E5 behaviour
$PY src/make_team_figures.py
```

Approximate times on the M3 Ultra: activation caches 1–5 minutes each; probe and direction analyses a few minutes; each generation run (E4b, E5b) 15–45 minutes, because generation runs one prompt at a time.

### Reproducing the TA follow-up

Run these commands from the **repository root**. The joint analysis uses the activation caches above. The generation review uses saved replies and cached model weights; it does not generate new replies. All pilot annotations and automated ratings are separate from the historical results.

```bash
.venv/bin/python frustration/src/goemotions_annotation.py build
.venv/bin/python frustration/src/joint_affect.py --pilot frustration/data/goemotions_pilot_ai_review.csv
.venv/bin/python frustration/src/evaluate_generations.py prepare
.venv/bin/python frustration/src/evaluate_generations.py score
.venv/bin/python frustration/src/evaluate_generations.py summarize
.venv/bin/python -m unittest discover -s frustration/tests -v
```

See the [annotation protocol](frustration/docs/goemotions_annotation.md), [joint-probe methods](frustration/docs/joint_affect.md), and [generation rubric](frustration/docs/generation_evaluation_rubric.md). Independent human annotations and generation ratings are pending; the supplied human forms are blank.

### Running on other models

Accept the model's access terms on Hugging Face and log in locally with `.venv/bin/hf auth login` from the repository root. Keep the token out of project files and Git. Model-access approval is separate from account authentication.

The [replication runner](frustration/docs/replication_runner.md) runs the frozen datasets through all 25 stages, isolates results and tracker entries by model, and checks hashes before resuming. The [model comparison record](MODEL_REPLICATIONS.md) gives the pinned Gemma command. Individual scripts still accept `--model meta-llama/Llama-3.1-8B-Instruct` or `--model google/gemma-2-9b-it`; use the compatibility adapter and record a revision for comparable runs.

## Two technical pitfalls we hit (Apple MPS / Qwen2.5)

- **Left-padded batches give NaN hidden states on MPS** at every precision. All code uses right padding and float32.
- **Raw text without the chat template triggers "massive activations" in Qwen2.5**: token norms of 1,000–10,000 instead of about 65, on arbitrary content tokens, which corrupt mean-pooled and last-token readouts. All inputs are wrapped in the chat template, and the cache scripts assert that no outliers remain.

Details are in the tracker's decision log.

## Data sources and provenance

- **Team dataset** (`Data/`, `Data-updated/`): built by the team; the PDFs in those folders describe it. `results.md` lists where the files differ from those descriptions.
- **Claude-written dataset** (`frustration/data/core_scenarios.txt`, `hard_scenarios.txt`): written by an AI assistant (Claude) as a stand-in before the team dataset existed, and kept as an independent second dataset. Not human-validated.
- **GoEmotions subset** (`frustration/data/goemotions_subset.csv`): sampled from [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (Demszky et al., 2020); see its dataset card for license terms.
- **TA follow-up annotations** (`frustration/data/goemotions_pilot_*`): one AI-assisted review, with item rationales and explicit provenance. These are exploratory judgments, not human gold labels.
- **Model weights** are not included; they are downloaded from HuggingFace.
- As planned in the proposal, the pipeline code and the first drafts of `results.md` and `experiment_tracker.md` were produced with an AI coding assistant (Claude Code). Results should be checked by the team before they go into the report.
