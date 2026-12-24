"""True pooled statistics, ratio-of-sums and strict seed-mean parity tests."""

import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.lineagecache_ivm import stats


class TestPooledStatsParity(unittest.TestCase):
    def test_strict_seed_parity_all_numeric_keys(self):
        rows = [
            {"seed": 42, "metrics": {"x": 1.0, "y": 2.0}},
            {"seed": 43, "metrics": {"x": 3.0, "y": 4.0}},
        ]
        agg = {"x": 2.0, "y": 3.0, "baseline": 1.0}
        with self.assertRaises(AssertionError):
            stats.assert_seed_parity(agg, rows)
        rows[0]["metrics"]["baseline"] = 1.0
        rows[1]["metrics"]["baseline"] = 1.0
        stats.assert_seed_parity(agg, rows)
        with self.assertRaises(AssertionError):
            stats.assert_seed_parity({"x": 2.5, "y": 3.0, "baseline": 1.0}, rows)
        with self.assertRaises(AssertionError):
            stats.assert_seed_parity({"x": 2.0, "y": 3.0}, rows)
        rows[0]["metrics"]["ok"] = True
        rows[1]["metrics"]["ok"] = True
        stats.assert_seed_parity(agg, rows)

    def test_ratio_of_sums_vs_ratio_of_means(self):
        base = [100.0, 100.0, 100.0, 2.0, 2.0, 2.0]
        meth = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
        pooled = stats.ratio_of_sums(base, meth)
        self.assertAlmostEqual(pooled, 306.0 / 9.0)
        per_seed = [stats.ratio_of_sums(base[:3], meth[:3]),
                    stats.ratio_of_sums(base[3:], meth[3:])]
        self.assertAlmostEqual(per_seed[0], 100.0)
        self.assertAlmostEqual(per_seed[1], 1.0)
        self.assertNotAlmostEqual(pooled, sum(per_seed) / 2.0)

    def test_pooled_wilcoxon_and_bootstrap(self):
        base = [[10.0, 12.0, 11.0, 9.0], [13.0, 10.0, 11.0, 10.0]]
        meth = [[5.0, 4.0, 5.5, 4.5], [6.5, 6.0, 5.5, 5.0]]
        out = stats.pooled_compare(base, meth, n_resamples=500)
        self.assertEqual(out["pooled_n"], 8)
        self.assertLess(out["wilcoxon_p_value"], 0.05)
        self.assertGreater(out["bootstrap_ci_lo"], 1.0)
        self.assertGreater(out["ratio_of_sums"], 1.0)
        self.assertGreater(out["bootstrap_ci_hi"], out["bootstrap_ci_lo"])

    def test_bootstrap_ci_reproducible(self):
        b = [5.0, 7.0, 6.0, 8.0, 4.0]
        m = [2.0, 3.0, 2.5, 4.0, 2.0]
        a = stats.paired_bootstrap_ratio_ci(b, m, n_resamples=300, seed=7)
        c = stats.paired_bootstrap_ratio_ci(b, m, n_resamples=300, seed=7)
        self.assertEqual(a["ci_lo"], c["ci_lo"])
        self.assertEqual(a["ci_hi"], c["ci_hi"])


if __name__ == "__main__":
    unittest.main()
