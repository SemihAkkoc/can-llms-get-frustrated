"""Compute only the requested headline metric, without unrelated E2/E3 metrics.

The bootstrap sampling and confidence interval code remains in headline_stats.py.
These functions preserve the masks and pairing used by probing.v2_metrics.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def implicit_auc(df, scores, negative_types):
    types = df.type.to_numpy()
    mask = np.isin(types, ["F_rep", "F_single"]) | np.isin(types, negative_types)
    labels = (df.emotion.to_numpy() == "frust").astype(int)
    return float(roc_auc_score(labels[mask], np.asarray(scores)[mask]))


def success_auc(df, scores):
    mask = np.isin(df.type.to_numpy(), ["F_rep", "F_single", "R_success"])
    labels = (df.emotion.to_numpy() == "frust").astype(int)
    return float(roc_auc_score(labels[mask], np.asarray(scores)[mask]))


def negative_auc(df, scores):
    return float(roc_auc_score((df.emotion.to_numpy() == "frust").astype(int), scores))


def repeated_pair_accuracy(df, scores):
    """F_rep > R_success by domain, including strict ties and missing-value rules.

    Each type occurs once per domain in the source. The existing bootstrap names
    repeated sampled domains separately, so each bootstrap occurrence stays a
    separate pair. Missing counterparts and NaN differences are omitted exactly
    as in probing.pair_acc's Series alignment and dropna.
    """
    types, groups, scores = df.type.to_numpy(), df.domain.to_numpy(), np.asarray(scores)
    left, right = types == "F_rep", types == "R_success"
    left_groups, right_groups = groups[left], groups[right]
    if len(set(left_groups)) != len(left_groups) or len(set(right_groups)) != len(right_groups):
        raise ValueError("Headline pair types must be unique within each bootstrap domain")
    counterpart = dict(zip(right_groups, scores[right]))
    aligned = np.array([counterpart.get(group, np.nan) for group in left_groups],
                       dtype=np.result_type(scores.dtype, np.float32))
    differences = scores[left] - aligned
    differences = differences[~np.isnan(differences)]
    return float(np.mean(differences > 0)) if len(differences) else float("nan")
