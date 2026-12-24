"""Algebraic state-equivalence cutoff soundness and ablation behavior."""

import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.lineagecache_ivm.backend import SimulatedBackend
from src.lineagecache_ivm.catalog import discover
from src.lineagecache_ivm.embedding import Embedder
from src.lineagecache_ivm.models import (FULL, NO_STATE_EQ_CUTOFF,
                                         SEMMV_UNARY)
from src.lineagecache_ivm.runner import run_pair_scenarios
from src.lineagecache_ivm.workload import build_pair_scenarios
from tests.helpers import register_rows


class TestStateEqCutoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = discover(allow_fallback=True)

    def _run(self, cfg):
        scenarios = build_pair_scenarios(self.catalog, self.catalog.keys(),
                                         seed=42, per_stratum=1, M=4,
                                         name_offset=4500)
        scs = [sc for sc in scenarios if sc.stratum == "B-Eq"]
        self.assertTrue(scs)
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        out = run_pair_scenarios(scs, backend, Embedder(real=False), cfg,
                                 tau_sem=0.5, salt="test:eq:" + cfg.name,
                                 seed=42, concurrency=2)
        return scs[0], out[scs[0].scenario_id]

    def test_full_absorbs_benign_text_with_cutoff(self):
        sc, rec = self._run(FULL)
        post = rec["post"]
        self.assertEqual(post.delta_patch, 1)
        self.assertEqual(post.state_eq_cutoff, 1)
        self.assertEqual(post.calls_patch, 1)
        self.assertEqual(post.calls_full, 0)
        self.assertEqual(post.output["row_assessments"],
                         rec["pre"].output["row_assessments"])

    def test_no_state_eq_cutoff_forces_downstream_rebuild(self):
        sc, rec = self._run(NO_STATE_EQ_CUTOFF)
        post = rec["post"]
        self.assertEqual(post.state_eq_cutoff, 0)
        self.assertEqual(post.calls_patch, 1)
        self.assertEqual(post.calls_full, 1)
        self.assertEqual(post.full_recompute, 1)

    def test_semmv_lacks_state_eq_cutoff(self):
        sc, rec = self._run(SEMMV_UNARY)
        post = rec["post"]
        self.assertEqual(post.state_eq_cutoff, 0)
        self.assertEqual(post.calls_patch, 1)
        self.assertEqual(post.calls_full, 1)


if __name__ == "__main__":
    unittest.main()
