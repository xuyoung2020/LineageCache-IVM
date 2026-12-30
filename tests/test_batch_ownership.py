"""Response ownership tests on temporary SQLite databases, without a model."""
import json
import unittest

from src.lineagecache_ivm.models import (
    PB_B1, PREFIXBATCH, FAIR_ROW_CACHE_B4_COL, UNCACHED_PREFIXBATCH, ProbeResult)
from src.lineagecache_ivm.prompts import parse_row_map, probe_microviews_with_retry
from src.lineagecache_ivm.sqlast import parse_select
from tests.test_concurrency_and_1n import (
    make_engine, make_records, make_task, new_db1n, QA_SQL, LABELS)


class Scripted:
    is_real = False

    def __init__(self, mode):
        self.mode = mode
        self.calls = 0
        self.first = None

    def probe_many(self, requests):
        values = [self.probe(r) for r in requests]
        return values[:-1] if self.mode == "short" else values

    def probe(self, req):
        self.calls += 1
        ids = req.prompt.split("Include EVERY ONE of the ")[1].split(
            " rows (")[1].split(")")[0].split(", ")
        if self.first is None:
            self.first = ids[0]
        retry = req.meta.get("microview_retry", 0)
        rows = {i: ["supports_low", 0] for i in ids}
        if self.mode == "omit" or (self.mode == "patch" and req.kind == "patch"):
            rows.pop(ids[-1])
        if self.mode == "extra" and self.first not in ids:
            rows[self.first] = ["refutes_low", 1]
            rows["90909090"] = ["refutes_low", 1]
        if self.mode == "retry":
            if not retry:
                rows.pop(ids[-1])
            else:
                rows[self.first] = ["refutes_low", 1]
        if self.mode == "duplicate" and not retry:
            raw = json.dumps(rows)
            return ProbeResult(text='{"rows":' + raw[:-1] + ',"' + ids[0]
                               + '":["refutes_low",1]}}')
        return ProbeResult(text=json.dumps({"rows": rows}),
                           error="transport" if self.mode == "error" else "")


class Ownership(unittest.TestCase):
    def engine(self, cfg, mode, count):
        db = new_db1n(make_records(count, priority=2))
        self.addCleanup(db.close)
        backend = Scripted(mode)
        return make_engine(db, backend, cfg), backend, db

    def test_foreign_ids_cannot_replace_cached_label(self):
        for cfg in (PB_B1, PREFIXBATCH):
            with self.subTest(size=cfg.prefix_batch_size):
                e, b, _ = self.engine(cfg, "extra", cfg.prefix_batch_size + 1)
                out = e.handle_query(make_task(QA_SQL))
                hit = e.handle_query(make_task(QA_SQL))
                self.assertTrue(hit.clean_hit)
                self.assertEqual(b.calls, 2)
                self.assertIn(b.first, out.tags["batch_audit"][1]["extra"])
                for r in (out, hit):
                    self.assertEqual(r.output["row_assessments"][b.first]["label"],
                                     "supports_low")
                    self.assertNotIn("90909090", r.output["row_assessments"])

    def test_retry_cannot_overwrite_success(self):
        e, b, _ = self.engine(PREFIXBATCH, "retry", 4)
        out = e.handle_query(make_task(QA_SQL))
        retry = out.tags["batch_audit"][1]
        self.assertEqual(retry["extra"], [b.first])
        self.assertEqual(retry["retry"], 1)
        self.assertEqual(len(retry["requested"]), 1)
        self.assertEqual(out.output["row_assessments"][b.first]["label"], "supports_low")

    def test_duplicate_keys_require_retry(self):
        e, b, _ = self.engine(PREFIXBATCH, "duplicate", 3)
        out = e.handle_query(make_task(QA_SQL))
        self.assertEqual(out.tags["batch_audit"][0]["duplicate"], [b.first])
        self.assertEqual(out.tags["batch_audit"][1]["requested"], [b.first])
        self.assertEqual(out.tags["status"], "complete")
        self.assertEqual(b.calls, 2)

    def test_ambiguous_json_and_normalized_aliases(self):
        for raw in ['{"rows":{"1":["supports",0],"row 1":["refutes",1]}}',
                    '{"rows":{},"rows":{"1":["supports",1]}}',
                    '{"rows":{"1":{"label":"supports","label":"refutes","flag":1}}}']:
            self.assertEqual(parse_row_map(raw, LABELS)[0], {})

    def test_incomplete_is_never_published(self):
        for cfg in (PREFIXBATCH, PB_B1, FAIR_ROW_CACHE_B4_COL, UNCACHED_PREFIXBATCH):
            with self.subTest(config=cfg.name):
                e, b, _ = self.engine(cfg, "omit", 5)
                out = e.handle_query(make_task(QA_SQL))
                self.assertEqual(out.tags["status"], "incomplete")
                self.assertTrue(out.tags["missing_ids"])
                self.assertFalse(out.output or e._entries or e._vmap or e._row_cache)
                b.mode = "valid"
                fresh = e.handle_query(make_task(QA_SQL))
                self.assertFalse(fresh.clean_hit)
                self.assertEqual(len(fresh.output["row_assessments"]), 5)

    def test_failed_patch_and_rebuild_preserve_old_cache(self):
        e, b, db = self.engine(PREFIXBATCH, "valid", 3)
        e.handle_query(make_task(QA_SQL))
        before = (dict(e._vmap), list(e._entries))
        cid = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30).rows[0]["child_id"]
        db.update_child_text(cid, "Edited", "page=2", "id=2")
        b.mode = "omit"
        out = e.handle_query(make_task(QA_SQL))
        self.assertTrue(out.patch_fallback)
        self.assertEqual(out.tags["status"], "incomplete")
        self.assertEqual((e._vmap, e._entries), before)
        self.assertEqual({a["kind"] for a in out.tags["batch_audit"]}, {"full", "patch"})

    def test_failed_patch_can_recover_by_full_rebuild(self):
        e, b, db = self.engine(PREFIXBATCH, "valid", 3)
        e.handle_query(make_task(QA_SQL))
        cid = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30).rows[0]["child_id"]
        db.update_child_text(cid, "Changed", "page=3", "id=1")
        b.mode = "patch"
        out = e.handle_query(make_task(QA_SQL))
        self.assertTrue(out.patch_fallback)
        self.assertEqual(out.tags["status"], "complete")
        self.assertEqual(len(out.output["row_assessments"]), 3)

    def test_batch_size_isolates_cached_decisions(self):
        e, b, _ = self.engine(PREFIXBATCH, "valid", 3)
        e.handle_query(make_task(QA_SQL))
        e.config.prefix_batch_size = 1
        out = e.handle_query(make_task(QA_SQL))
        self.assertEqual(out.vmap_hits, 0)
        self.assertEqual(b.calls, 4)

    def test_transport_error_cannot_publish(self):
        e, _, _ = self.engine(PB_B1, "error", 1)
        out = e.handle_query(make_task(QA_SQL))
        self.assertEqual(out.tags["status"], "incomplete")
        self.assertFalse(e._entries or e._vmap or out.output)

    def test_ambiguous_input_ids_rejected_before_dispatch(self):
        b = Scripted("valid")
        with self.assertRaises(ValueError):
            probe_microviews_with_retry(b, make_task(QA_SQL), [{"rid": 1}, {"rid": "1"}], 1)
        self.assertEqual(b.calls, 0)

    def test_backend_cardinality_error_cannot_publish(self):
        e, _, _ = self.engine(PB_B1, "short", 2)
        with self.assertRaises(ValueError):
            e.handle_query(make_task(QA_SQL))
        self.assertFalse(e._entries or e._vmap)
