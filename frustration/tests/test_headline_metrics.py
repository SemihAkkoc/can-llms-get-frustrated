"""Selected headline metrics retain the historical bootstrap estimands exactly."""
import ast
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import headline_metrics as H
import probing as P


def bootstrap_function():
    # Load just the unchanged bootstrap function, without executing the analysis
    # script's argument parsing, cache loading or experiments.
    module = ast.parse((SRC / "headline_stats.py").read_text())
    node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "boot")
    only_function = ast.Module(body=[node], type_ignores=[])
    namespace = {"np": np, "pd": pd}
    exec(compile(only_function, "headline_stats.py:boot", "exec"), namespace)
    return namespace["boot"]


class HeadlineMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = pd.read_csv(SRC.parent / "data" / "synthetic_contrastive.csv")
        cls.frame = frame[(frame["set"] == "v2") & (frame.type != "F_exp")].reset_index(drop=True)
        rng = np.random.default_rng(723)
        cls.a, cls.b = rng.normal(size=(2, len(cls.frame)))

    def test_selected_auc_and_pair_metrics_match_full_original_metrics(self):
        for dtype in (np.float32, np.float64):
            score = self.a.astype(dtype)
            old = P.v2_metrics(self.frame, score)
            self.assertEqual(H.implicit_auc(self.frame, score, P.NEG_TYPES), old["auc_v2_impl"])
            self.assertEqual(H.success_auc(self.frame, score), old["auc_vs_R_success"])
            self.assertEqual(H.repeated_pair_accuracy(self.frame, score), old["pair_rep"])
            labels = (self.frame.emotion == "frust").to_numpy(dtype=int)
            self.assertEqual(H.negative_auc(self.frame, score),
                             P.auc(labels, score, np.ones(len(labels), dtype=bool)))

    def test_bootstrap_points_intervals_and_p_values_match_exactly(self):
        boot = bootstrap_function()
        old_functions = [lambda d, s: P.v2_metrics(d, s)["auc_v2_impl"],
                         lambda d, s: P.v2_metrics(d, s)["auc_vs_R_success"],
                         lambda d, s: P.pair_acc(d, s, "F_rep", "R_success")[0]]
        new_functions = [lambda d, s: H.implicit_auc(d, s, P.NEG_TYPES),
                         H.success_auc, H.repeated_pair_accuracy]
        for old, new in zip(old_functions, new_functions):
            with self.subTest(metric=new.__name__):
                expected = boot(self.frame, self.a, self.b, old, n=31, seed=0)
                observed = boot(self.frame, self.a, self.b, new, n=31, seed=0)
                self.assertEqual(expected, observed)

    def test_pairing_preserves_order_ties_missing_counterparts_and_nan(self):
        frame = pd.DataFrame({"type": ["R_success", "F_rep", "F_rep", "R_success", "F_rep", "F_rep", "R_success"],
                              "domain": ["a", "c", "a", "b", "b", "d", "d"]})
        score = np.array([2., 5., 2., 4., 6., np.nan, 0.])
        self.assertEqual(H.repeated_pair_accuracy(frame, score),
                         P.pair_acc(frame, score, "F_rep", "R_success")[0])


if __name__ == "__main__":
    unittest.main()
