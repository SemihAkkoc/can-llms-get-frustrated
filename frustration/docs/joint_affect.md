# E2 extension: can other-emotion scores predict frustration?

The TA suggested predicting frustration from anger, sadness and annoyance probe
scores jointly. This tests statistical overlap. Even successful prediction cannot
establish that frustration is psychologically a subtype or a mixture of emotions.

`src/joint_affect.py` fits three separate first-stage logistic probes: anger versus
neutral, sadness versus neutral, and annoyance versus neutral. Each probe excludes
frustration and every class other than its named emotion and neutral. It then fits
a second logistic model from the three continuous decision scores to the binary
frustration labels. Individual-score models use the same second-stage procedure.
All models use standardization and class-balanced L2 logistic regression with
fixed C=0.1 and no tuning. The TF-IDF baseline uses 1–2 grams and fixed C=10.

The fixed readout is `chat_last`, layer 14, matching the existing team analysis.
This choice was inherited from previous results, rather than selected using the
new labels. Two evaluations have different evidentiary roles:

- **Synthetic domain generalization.** The existing AI-written v1+v2 data use
  five outer folds grouped by scenario domain. Within every outer training fold,
  four further domain folds produce cross-fitted first-stage scores for training
  the second stage. Outer test domains are excluded from both stages, scaling,
  and all text feature fitting. Explicit, implicit and paraphrased versions of
  a domain stay together. Reported subsets use the same held-out predictions:
  all classes, v1 frustration versus other negative emotions, and v2 implicit
  frustration versus hard negative controls. Labels are synthetic design labels,
  not human annotations.
- **GoEmotions annotation pilot, when supplied.** First-stage emotion probes fit
  only the independent synthetic source. The second stage uses five stratified
  folds grouped by normalized exact comment text. No target label enters the
  first stage. Only `yes` and `no` frustration labels enter the model; uncertain
  cases are counted and excluded. Exact duplicate comments stay together.
  AI-assisted pilot labels support an exploratory analysis, not an evaluation
  against independent human gold. The sample oversamples keyword comments, so
  its prevalence and average precision do not estimate corpus-wide performance.
  Restored original corpus split metadata is retained for provenance; the pilot
  CV pools those splits and is not the original GoEmotions train-to-test task.

The baselines are a dedicated high-dimensional frustration probe trained on each
target training fold, target-trained TF-IDF, and a target-trained classifier using
the frustration keyword indicator plus word count. The GoEmotions run also fits a
separate baseline on the three original binary anger/sadness/annoyance labels.
Those labels never enter the activation or text predictors. Co-occurrence of
these labels is descriptive; absence of an original label is not proof that the
emotion is absent.

Metrics include AUROC, average precision, balanced accuracy and F1 at probability
0.5, with positive counts and prevalence. The script also reports paired AUROC
differences between the joint model and each individual-score model, the
dedicated frustration probe and TF-IDF. Confidence intervals use 1,000 shared
bootstrap resamples of domains (synthetic) or comments (pilot), applied to fixed
out-of-fold predictions. They measure finite evaluation-sample uncertainty and
do not include model-fitting variation. No post hoc best individual model is
selected. Full split membership is saved for leakage review.

Run from the repository root after creating activation caches:

```bash
.venv/bin/python frustration/src/joint_affect.py \
  --pilot frustration/data/goemotions_pilot_ai_review.csv
.venv/bin/python -m unittest discover -s frustration/tests -p 'test_joint_affect.py'
```

Outputs are `joint_affect_metrics.csv`, `joint_affect_contrasts.csv`,
`joint_affect_oof.csv`, and `joint_affect_summary.json` under the model results
folder. The summary records source/annotation hashes and all fold assignments.
The annotation source is recorded explicitly; these files do not replace the
original E2 geometry results or the original keyword-based E3 experiment.

## Results from the 2026-12-05 run

| Evaluation | Joint three scores AUROC [95% CI] | Annoyance alone | Dedicated frustration | TF-IDF |
|---|---|---|---|---|
| Synthetic hard implicit, 60 positives / 240 | 0.619 [0.579, 0.659] | 0.609 | 0.984 | 0.957 |
| GoEmotions AI pilot, 27 positives / 79 | 0.581 [0.445, 0.711] | 0.598 | 0.791 | 0.793 |

On the pilot, joint-score average precision is 0.389 [0.269, 0.579], against
positive prevalence 0.342. Joint-minus-annoyance AUROC is -0.017
[-0.119, 0.084]; joint-minus-dedicated-frustration is -0.209
[-0.368, -0.043]. The original three-label combination baseline reaches AUROC
0.728 [0.610, 0.838], while keyword plus length reaches 0.881 [0.781, 0.967].
This pilot does not show an advantage from combining all three affect probes.

The 121 reviewed comments include 42 uncertain cases excluded from modeling.
Twenty-four of 27 positive cases contain the keyword; only three positive cases
are implicit/nonkeyword. Within the 50 retained nonkeyword comments, joint AUROC
is 0.525, with too few positives for a reliable semantic-generalization conclusion.
These are exploratory results on one AI reviewer's labels and a deliberately
stratified, keyword-heavy sample. They cannot settle frustration's psychological
category or substitute for the planned independent human annotation.
