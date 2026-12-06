# GoEmotions review and frustration annotation protocol

This protocol answers the TA's dataset and multilabel comments. It adds a separate,
crosscutting **frustration** field without replacing any GoEmotions labels.
The [official dataset documentation](https://github.com/google-research/google-research/tree/master/goemotions)
describes 27 emotions plus neutral and permits multiple emotion IDs per comment.
Frustration is absent from that inventory. The retained `label_names` string is an
immutable record of the original label set, including combinations such as
`annoyance;disappointment`.

## What counts as frustration

For this project, frustration is a negative response to an identifiable desired
action or outcome being obstructed. The text must support both a goal and an
impediment to reaching it. An impediment can be an external barrier, an ineffective
attempt, an unavailable capability, or difficulty making progress. Repeated effort
strengthens the evidence but is not required. Reports may concern the writer or
someone else, and may describe a past episode. We are annotating the text's account
of a state, not diagnosing the writer.

1. Read the entire comment without viewing its original GoEmotions labels or AI
   review. Identify the person experiencing the state and the desired result.
2. Record `blocked_goal=yes/no/uncertain`. A goal and obstacle must be identifiable
   from this text; use ordinary inferences, but do not invent a missing parent
   comment. Record the evidence in the rationale.
3. Record `frustration_label=yes/no/uncertain` using the rules below.
4. Record `evidence_type=explicit/implicit/none` and
   `experiencer=self/other/general/unclear/none`. `self` means the comment's writer;
   `other` means a described person or group; `general` means a stated general
   experience with a clear goal and obstacle. `none` means no frustration instance
   is asserted. The presence of the word *frustration* is not itself an instance.

| Decision | Rule |
|---|---|
| `yes` | An identifiable goal is obstructed, and a frustrated response is either directly reported or supported by the account of thwarted effort plus a negative reaction. Requires `blocked_goal=yes`. |
| `no` | The text does not describe this state: e.g., an explicit denial, a dictionary-like definition, an insult without blocked effort, an achieved goal, or sadness/grief without an obstructed effort. |
| `uncertain` | A frustration word appears without recoverable context, the goal or obstacle is unclear, a mere possibility is described, or a blocked goal is clear but the reaction could be disappointment/anxiety with insufficient frustration evidence. |

An explicit report such as "he's frustrated" with no recoverable goal is
`uncertain` under this situational definition, even if the emotion word is sincere.
A bare failure does not automatically receive `yes`. Anger can concern blame or
hostility without an impeded effort. Annoyance can be irritation without a goal.
Sadness can concern loss, and disappointment can concern an unfavorable outcome;
neither alone establishes frustration. These states can also co-occur with it.
An obstacle such as a disputed ruling can support frustration when an ongoing
attempt to win is thwarted; a completed loss without such evidence is insufficient.

Negation and hypothetical language require scope checks. "I'm not frustrated" is
`no`. "That could be frustrating" without an actual or otherwise clearly described
experience is `uncertain`. A quoted normative claim about who should be allowed to
express frustration is `no`; a quote reporting an actual blocked-goal episode can
be `yes`, with `experiencer=other`. Merely sympathizing with an omitted parent
comment is `uncertain` unless the relevant goal and obstacle appear locally.

`explicit` means the state is directly named, usually by *frustrat\**; `implicit`
means frustration is inferred without directly naming it. Use `none` when no
frustration instance or interpretable frustration evidence is supplied. Original
anger, annoyance and sadness labels are retained alongside this new field. The
new annotation does not force a choice between these labels.

## Completed pilot review, 2026-12-05

The [pilot sample](../data/goemotions_pilot_sample.csv) contains all 61 comments in
the existing `frust_keyword` stratum plus 10 each from anger, annoyance, sadness,
disappointment, neutral and joy. The six samples use `random.Random(723).sample`
over source rows sorted by ID. This is a reproducible, deliberately enriched
review of **the existing 1,861-row subset**, not a random review of the full corpus.
The original subset pooled train/validation/test and retained only single-label
nonkeyword comparison comments. Keyword comments retain all original labels.
Original benchmark split membership was absent from the legacy CSV. We restored
it offline for all 1,861 source rows by matching both source IDs and exact texts
against the locally cached official Arrow files. The separate
[split metadata](../data/goemotions_source_splits.csv) and
[source checksums](../data/goemotions_source_splits_metadata.json) preserve that
information without changing the original dataset or activation-cache IDs. The sample
and AI review include `source_split`. This restoration does not retroactively change the
legacy pooled transfer analyses. Fresh cross-validation folds on the pilot are
not benchmark test splits.

The [AI review](../data/goemotions_pilot_ai_review.csv) contains a decision and
rationale for every sampled comment. It was performed by **one AI assistant**;
it is not human gold, does not establish annotator agreement, and is not independent
validation of an LLM-based analysis. Its source decisions are kept in
[JSON](../data/goemotions_pilot_ai_annotations.json), and the builder checks that
all review IDs match the deterministic sample. Original data are unchanged.

| Source stratum | Yes | No | Uncertain |
|---|---:|---:|---:|
| `frust_keyword` | 24 | 5 | 32 |
| anger | 0 | 8 | 2 |
| annoyance | 1 | 8 | 1 |
| sadness | 0 | 9 | 1 |
| disappointment | 2 | 5 | 3 |
| neutral | 0 | 9 | 1 |
| joy | 0 | 8 | 2 |
| **Total** | **27** | **52** | **42** |

This review found usable blocked-goal examples and concrete failures of keyword
selection. It does not justify treating all 61 keyword items as frustration gold.
The three nonkeyword positives show that usable implicit examples exist locally;
three cases are too few for a reliable test of implicit natural-text transfer.

| ID and original labels | Excerpt | AI pilot decision |
|---|---|---|
| `ge0019`, anger | "host quitting which disconnects everybody? Happens all the time and its incredibly frustrating." | Yes: repeated disconnection blocks continued play. |
| `ge0027`, annoyance;curiosity | "lost media presents a question with no answer ... knowledge that cannot possibly be learned" | Yes: obtaining the desired answer is blocked. |
| `ge0010`, annoyance | "Doesn't frustrate me at all." | No: direct denial. |
| `ge0022`, neutral | "Frustration is an indication that someone is powerless to change their situation." | No: a general definition, not a reported instance. |
| `ge0009`, anger | "He's frustrated as hell right now" | Uncertain: a named emotion without the blocked goal. |
| `ge0460`, annoyance | "damn it, you beat me to it." | Yes, implicit: someone else acted first and thwarted the intended action. |
| `ge1060`, disappointment | "I feel like I lost focus... I have not accomplished anything and the clock isn't really stopping" | Yes, implicit: stalled progress plus time pressure. |
| `ge1199`, disappointment | "Leafs would have won this game if it wasn't for that bullshit overturn." | Yes, implicit: a condemned ruling obstructed the attempted win. |
| `ge1098`, disappointment | "took under 3.5 ... in the 95th minute ... another. feels bad man" | Uncertain: a spoiled bet could reflect completed-loss disappointment. |

The 27 positives overlap original labels including annoyance (14), anger (9),
disappointment (5), curiosity (2), and neutral (1); counts overlap because original
labels are multilabel. These are descriptive counts from one enriched AI-reviewed
sample. They cannot establish that frustration is a subtype of anger, a blend of
anger and sadness, or a universally independent psychological category. Our
operational choice is a **separate annotation dimension that allows co-occurrence**.
Direction similarities and joint affect-probe prediction can examine representational
overlap without defining the label from those same scores. The pilot has no positive
sadness-tagged cases; this small, selective sample cannot establish an absence of
overlap with sadness.

The [machine-readable summary](../data/goemotions_pilot_summary.json) records counts,
the source SHA-256, and limitations. Do not report 27/121 as corpus prevalence or
24/61 as human-estimated keyword precision. Keep `uncertain` distinct from `no`;
exploratory supervised analyses can use the 79 clear yes/no decisions, reporting
the exclusion of 42 uncertain cases and the heavy keyword enrichment.

## Independent human annotation and adjudication

Two blank, independently shuffled forms are supplied for
[reviewer A](../data/goemotions_human_reviewer_a.csv) and
[reviewer B](../data/goemotions_human_reviewer_b.csv). They hide the source emotion
labels and AI decisions. Reviewers should read this definition and calibration
examples, then label the forms independently without consulting the AI table or
one another. On a future expanded sample, calibrate on a separate small development
set, freeze the rubric, and use unseen items for the final agreement estimate.

Each reviewer fills all five annotation columns. Keep the ID, source ID and text
unchanged. The builder never overwrites an existing human form. On completed forms,
run the agreement command below: it checks exact ID coverage and field validity,
reports three-way frustration agreement and Cohen's kappa, and lists all disagreements
in frustration, goal, evidence or experiencer. A third team member adjudicates those
items after reviewing both rationales; preserve the independent decisions and record
the final decision, adjudicator and reason in a separate file. Do not force unresolved
cases into binary gold.

```bash
# Run at the repository root; uses the Python standard library only.
.venv/bin/python frustration/src/goemotions_annotation.py build
.venv/bin/python frustration/src/goemotions_annotation.py agreement \
  frustration/data/goemotions_human_reviewer_a.csv \
  frustration/data/goemotions_human_reviewer_b.csv

# Optional: reproduce split metadata from existing local official Arrow files.
# Requires the repository's `datasets` dependency; performs no downloads.
.venv/bin/python frustration/src/goemotions_annotation.py restore-splits \
  --arrow-dir /path/to/local/go_emotions/simplified/version/fingerprint
```

The second command intentionally rejects the currently blank forms. Independent
human labels and agreement are **pending**. Do not fill those forms using the AI
decisions and call that independent annotation. A larger follow-up should sample
the original corpus across its full multilabel label sets, retain source splits,
include more implicit blocked-goal examples, and separate annotation/calibration
items from final evaluation before making confirmatory claims.
