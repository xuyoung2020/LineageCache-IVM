"""AST anti-shortcut gate for LineageCache-IVM."""

import os
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.lineagecache_ivm import audit, prompts


class TestNoParserShortcut(unittest.TestCase):
    def test_ast_gate_passes(self):
        result = audit.audit()
        self.assertTrue(result["passed"], result["violations"])
        self.assertGreaterEqual(result["n_files"], 18)
        self.assertEqual(result["violations"], [])

    def test_engine_and_prompts_have_no_oracle_import_or_context_text(self):
        for fname in ("engine.py", "prompts.py", "sqlast.py", "db.py",
                      "runner.py", "backend.py"):
            path = os.path.join(REPO, "src", "lineagecache_ivm", fname)
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
            for forbidden in ("eval_oracle", "from .catalog", "import catalog",
                              "from .workload", "import workload",
                              "context_text", "Qwen2.5-0.5B"):
                self.assertNotIn(forbidden, src, f"{fname} contains {forbidden}")

    def test_ast_gate_catches_regex_import_and_text_parser(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "engine.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write("import re\n\ndef f(x):\n    return re.search('a', x)\n")
            violations = audit.audit_file(path)
            kinds = {v["kind"] for v in violations}
            self.assertIn("regex_or_text_parser_import", kinds)
            self.assertIn("text_parser_call", kinds)

    def test_patch_prompt_is_clean_and_matches_full_row_schema(self):
        from src.lineagecache_ivm.models import TaskPlan
        from src.lineagecache_ivm.prompts import build_full_prompt, build_patch_prompt
        task = TaskPlan(
            task_id="t", spec_id="s", db_key="d", query_text="q",
            sql_template="SELECT 1", partition=0, limit=2,
            label_question="is it us?", unit_name="row",
            allowed_labels=("us", "non_us"), positive_label="us",
            flag_rule="flag rule")
        rows = [
            {"rid": 1, "text": "a", "text2": "b", "detail_text": "c",
             "score": 1.0, "priority": 2, "status": "active"},
            {"rid": 2, "text": "d", "text2": "e", "detail_text": "f",
             "score": 2.0, "priority": 4, "status": "critical"},
        ]
        full = build_full_prompt(task, rows)
        patch = build_patch_prompt(task, rows[:1], ["2"],
                                   {"flagged_count": 99,
                                    "category_counts": {"us": 88}})
        self.assertNotIn("Cached synthesis", patch)
        self.assertNotIn("category_counts", patch)
        self.assertNotIn("flagged_count", patch)
        self.assertNotIn("Removed", patch)
        # Header/instructions identical to full assessment up to rows.
        self.assertTrue(patch.startswith(
            full.split("Rows:")[0] + "Rows:\n"))
        self.assertIn("ROW 1 ", patch)
        self.assertNotIn("ROW 2 ", patch)

    def test_malformed_long_json_stray_quote_is_repaired(self):
        from src.lineagecache_ivm.prompts import parse_row_map
        bad = ('{"rows":{"868":["other",0],"894":["other",0"],'
               '"895":["other",0]},"summary":"all other"}')
        parsed, summary, info = parse_row_map(bad, ("europe", "other"))
        self.assertTrue(info["json_ok"])
        self.assertTrue(info["json_repaired"])
        self.assertEqual(set(parsed.keys()), {"868", "894", "895"})
        self.assertEqual(parsed["894"]["label"], "other")
        self.assertFalse(parsed["894"]["flag"])
        self.assertEqual(summary, "all other")
        good, _s, info2 = parse_row_map(
            '{"rows":{"1":["europe",1]},"summary":"x"}', ("europe", "other"))
        self.assertTrue(info2["json_ok"])
        self.assertFalse(info2["json_repaired"])
        self.assertEqual(good["1"]["flag"], True)

    def test_numeric_shorthand_labels_are_normalized(self):
        from src.lineagecache_ivm.prompts import parse_row_map
        txt = ('{"rows":{"144":["california",1],"221":[0,0],'
               '"296":[0,1]},"summary":"mixed"}')
        parsed, _summary, info = parse_row_map(txt, ("california", "other"))
        self.assertTrue(info["json_ok"])
        self.assertEqual(set(parsed.keys()), {"144", "221", "296"})
        self.assertEqual(parsed["144"]["label"], "california")
        self.assertTrue(parsed["144"]["flag"])
        self.assertEqual(parsed["221"]["label"], "other")
        self.assertFalse(parsed["221"]["flag"])
        self.assertEqual(parsed["296"]["label"], "other")
        self.assertTrue(parsed["296"]["flag"])
        txt2 = '{"rows":{"1":["0",0],"2":[1,1]},"summary":"x"}'
        parsed2, _s, info2 = parse_row_map(txt2, ("europe", "other"))
        self.assertTrue(info2["json_ok"])
        self.assertEqual(parsed2["1"]["label"], "other")
        self.assertEqual(parsed2["2"]["label"], "europe")

    def test_trailing_comma_json_is_repaired(self):
        from src.lineagecache_ivm.prompts import parse_row_map
        parsed, _s, info = parse_row_map(
            '{"rows":{"1":["other",0],},"summary":"x"}', ("europe", "other"))
        self.assertTrue(info["json_ok"])
        self.assertTrue(info["json_repaired"])
        self.assertEqual(set(parsed.keys()), {"1"})

    def test_row_serializer_drops_hidden_fields_and_row_labels(self):
        row = {
            "rid": 7, "text": "real text", "text2": "ctx",
            "detail_text": "details", "score": 1.0, "priority": 2,
            "status": "active",
        }
        line = prompts.serialize_row_line(row)
        for key in ("label", "hidden", "address", "raw_country", "country"):
            self.assertNotIn(key + "=", line)
        self.assertIn("ROW 7", line)


if __name__ == "__main__":
    unittest.main()
