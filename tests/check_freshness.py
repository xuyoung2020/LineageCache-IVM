"""Public freshness gate using the join fixtures shipped with this release.

Four state transitions are compared with a newly instantiated uncached engine
for each batch size. No third-party test module or dataset is required.
"""
from dataclasses import replace
import unittest

from src.lineagecache_ivm.backend import SimulatedBackend
from src.lineagecache_ivm.models import PB_B1, PB_B4, UNCACHED_PREFIXBATCH, RowRecord
from src.lineagecache_ivm.sqlast import parse_select
from tests.test_concurrency_and_1n import (
    QA_SQL, QB_SQL, make_engine, make_records, make_task, new_db1n,
    register_records, fresh_output, synth,
)


class JoinTransitions:
    def setUp(self):
        records = make_records(9)
        self.db = new_db1n(records)
        self.addCleanup(self.db.close)
        self.model = SimulatedBackend()
        register_records(self.model, records)
        self.reader = make_engine(self.db, self.model, self.policy)
        self.reference = replace(UNCACHED_PREFIXBATCH, prefix_batch_size=self.policy.prefix_batch_size)
        self.a = make_task(QA_SQL, task_id="by_priority")
        self.b = make_task(QB_SQL, task_id="by_key")
        self.rows = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30).rows
        self.initial = self.compare(self.a)
        self.assertEqual(self.initial["flagged_count"], 0)

    def compare(self, task):
        actual = self.reader.handle_query(task)
        self.assertEqual(actual.tags["status"], "complete")
        ref = fresh_output(self.db, self.model, task, cfg=self.reference)
        self.assertEqual(actual.output["row_assessments"], ref["row_assessments"])
        self.assertEqual(synth(actual.output), synth(ref))
        return actual.output["synthesis"]

    def test_flag_on_and_off(self):
        key = self.rows[-1]["child_id"]
        for status, expected in (("critical", 1), ("active", 0)):
            self.db.update_child_operational(key, child_status=status)
            self.assertEqual(self.compare(self.a)["flagged_count"], expected)

    def test_refresh_from_other_order(self):
        self.compare(self.b)
        for n in range(2):
            self.db.update_child_operational(self.rows[n]["child_id"], child_status="critical")
            self.assertEqual(self.compare(self.b)["flagged_count"], n + 1)
            self.assertEqual(self.compare(self.a)["flagged_count"], n + 1)

    def test_replace_child(self):
        target = self.rows[2]
        key = target["child_id"]
        self.db.delete_child(key)
        self.compare(self.a)
        rec = RowRecord("db", key, "Revised observation supports the claim.",
                        "evidence", "replacement", meta={"priority": 2, "status": "critical"},
                        label="supports_low")
        self.db.insert_child(key, target["parent_id"], rec.text, rec.text2,
                             rec.detail_text, 2, "critical", "2026")
        register_records(self.model, [rec])
        self.assertEqual(self.compare(self.a)["flagged_count"], 1)

    def test_rerank_after_priority_edit(self):
        for row in self.rows:
            self.db.update_child_operational(row["child_id"], child_status="critical")
        before = self.compare(self.a)["top_flagged_ids"]
        self.assertEqual(len(before), 3)
        promoted = next(r for r in self.rows if str(r["rid"]) not in before)
        self.db.update_child_operational(promoted["child_id"], child_priority=8)
        after = self.compare(self.a)["top_flagged_ids"]
        self.assertIn(str(promoted["rid"]), after)
        self.assertNotEqual(before, after)


class SingleRow(JoinTransitions, unittest.TestCase):
    policy = PB_B1


class FourRows(JoinTransitions, unittest.TestCase):
    policy = PB_B4


def run_and_count():
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c)
                               for c in (SingleRow, FourRows))
    result = unittest.TestResult()
    suite.run(result)
    issues = result.failures + result.errors
    passed = len(issues) == 0 and result.testsRun == 8 and not result.skipped
    return dict(passed=passed, n_tests=result.testsRun, n_subtests=result.testsRun,
                n_passed_subtests=result.testsRun - len(issues) - len(result.skipped),
                failures=[str(case) + "\n" + msg for case, msg in issues],
                errors=[str(case) for case, _ in result.errors])


if __name__ == "__main__":
    unittest.main()
