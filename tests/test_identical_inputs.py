"""Identical-input invariant across all compared methods."""

import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.lineagecache_ivm.backend import SimulatedBackend
from src.lineagecache_ivm.catalog import discover
from src.lineagecache_ivm.embedding import Embedder
from src.lineagecache_ivm.models import (E1_PART_A_METHODS, FULL,
                                         UNCACHED_LOTUS, TaskPlan)
from src.lineagecache_ivm.prompts import serialize_row_line, rows_from_records
from src.lineagecache_ivm.runner import MethodRunner
from src.lineagecache_ivm.workload import build_trace
from tests.helpers import register_rows


class TestIdenticalInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = discover(allow_fallback=True)

    def test_all_methods_receive_identical_query_and_row_sets(self):
        trace = build_trace(self.catalog, self.catalog.keys(), seed=42,
                            n_tasks=8, w=0.2, M=4, c=2, n_specs=2,
                            part="test", name_offset=0, smoke=True)
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        emb = Embedder(real=False)
        ref = None
        for cfg in E1_PART_A_METHODS:
            runner = MethodRunner(
                trace.initial_rows_by_db, trace.bucket_maps, backend, emb, cfg,
                tau_sem=0.9, salt=f"id:{cfg.name}", seed=42, concurrency=2)
            res = runner.run_trace(trace)
            runner.close()
            self.assertEqual(len(res.outcomes), len(trace.tasks))
            digs = [(o.task_id, o.query_text_digest, o.retrieved_rset_digest)
                    for o in res.outcomes]
            if ref is None:
                ref = digs
            else:
                self.assertEqual(digs, ref, f"method {cfg.name} differs")

    def test_no_method_specific_context_text_path(self):
        trace = build_trace(self.catalog, self.catalog.keys(), seed=42,
                            n_tasks=4, w=0.0, M=4, c=2, n_specs=2,
                            part="test", name_offset=0, smoke=True)
        for task in trace.tasks:
            self.assertIsInstance(task, TaskPlan)
            self.assertFalse(hasattr(task, "context_text"))
            self.assertNotIn("context_text", task.tags)
            self.assertNotIn("extra_context", task.tags)
        for spec in self.catalog.dbs.values():
            rows = rows_from_records(spec.active_rows[:3],
                                     [int(r.rid) for r in spec.active_rows[:3]])
            prompt = serialize_row_line(rows[0])
            self.assertTrue(prompt.startswith("ROW "))

    def test_live_snapshots_and_mutations_replayed_identically(self):
        trace = build_trace(self.catalog, self.catalog.keys(), seed=42,
                            n_tasks=8, w=0.2, M=4, c=2, n_specs=2,
                            part="test", name_offset=0, smoke=True)
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        emb = Embedder(real=False)
        outs = {}
        for cfg in [FULL, UNCACHED_LOTUS]:
            runner = MethodRunner(
                trace.initial_rows_by_db, trace.bucket_maps, backend, emb, cfg,
                tau_sem=0.9, salt=f"snap:{cfg.name}", seed=42, concurrency=2)
            res = runner.run_trace(trace)
            runner.close()
            self.assertGreaterEqual(res.executed_mutations,
                                    trace.executed_mutations_expected)
            outs[cfg.name] = [(o.retrieved_rset_digest, o.query_text_digest)
                              for o in res.outcomes]
        self.assertEqual(outs[FULL.name], outs[UNCACHED_LOTUS.name])
        self.assertGreater(len(trace.mutations_flat), 0)


if __name__ == "__main__":
    unittest.main()
