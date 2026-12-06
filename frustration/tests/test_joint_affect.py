import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joint_affect as J


class JointAffectTests(unittest.TestCase):
    def make_data(self):
        rng = np.random.default_rng(723)
        emotions = np.tile(["anger", "sad", "annoy", "neutral", "frust"], 10)
        groups = np.repeat(["domain_%02d" % i for i in range(10)], 5)
        x = rng.normal(size=(len(emotions), 8))
        return x, emotions, groups

    def test_frustration_rows_cannot_train_affect_probes(self):
        x, emotions, _ = self.make_data()
        test_x = x[:4].copy()
        baseline = J.emotion_scores(x, emotions, test_x)
        altered = x.copy()
        altered[emotions == "frust"] = 1e6
        np.testing.assert_allclose(baseline, J.emotion_scores(altered, emotions, test_x))

    def test_inner_fold_domain_isolation_and_coverage(self):
        x, emotions, groups = self.make_data()
        scores, audit = J.crossfit_emotions(x, emotions, groups)
        self.assertTrue(np.isfinite(scores).all())
        test_groups = []
        for split in audit:
            self.assertFalse(set(split["train_groups"]) & set(split["test_groups"]))
            test_groups.extend(split["test_groups"])
        self.assertCountEqual(test_groups, np.unique(groups))

    def test_cached_activation_order_is_checked(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.npz"
            np.savez(path, ids=["one", "two"], chat_last=np.zeros((2, 2, 3)))
            with self.assertRaisesRegex(ValueError, "IDs do not match"):
                J.load_readout(path, ["two", "one"], "chat_last", 1)

    def test_unambiguous_labels_required(self):
        x, emotions, _ = self.make_data()
        target = pd.DataFrame({"id": ["x", "y", "z"], "text": ["a", "b", "c"],
                               "frustration_label": ["yes", "no", "no"],
                               "label_names": ["anger", "sadness", "neutral"]})
        with self.assertRaisesRegex(ValueError, "at least two"):
            J.target_oof(target, x[:3], pd.DataFrame({"emotion": emotions}), x)


if __name__ == "__main__":
    unittest.main()
