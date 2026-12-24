"""Hard static anti-shortcut AST gate for LineageCache-IVM.

Enforces:
  * zero regular-expression / text-parser shortcut imports or calls anywhere
    in the package,
  * no hidden-label / oracle / catalog / workload imports or literals in the
    runtime modules (engine, prompts, sqlast, db, runner, backend),
  * no direct SQLite access in engine/prompts/sqlast (SQL goes through the
    RuntimeDB write wrapper / execute_query).
"""

from __future__ import annotations

import ast
import json
import os
import sys
from typing import Any, Dict, List

PACKAGE = os.path.dirname(os.path.abspath(__file__))
RESTRICTED = {"engine.py", "prompts.py", "sqlast.py", "db.py", "runner.py",
              "backend.py"}
NO_ORACLE = {"engine.py", "prompts.py", "sqlast.py", "db.py", "runner.py",
             "backend.py"}
FORBIDDEN_MODULES = {"catalog", "eval_oracle", "workload", "tfidf"}
HIDDEN_EXACT = {
    "address", "country", "rating", "category", "ground_truth", "truth",
    "hidden", "pair_truth", "labels", "eval_oracle", "catalog", "nationality",
    "raw_address", "raw_country", "raw_rating", "raw_nationality",
}
BANNED_IMPORTS = {"re", "regex", "difflib", "fnmatch"}
# The honest adversarial rubric baseline is strictly offline; it is the ONLY
# module allowed to import ``re`` (documented baseline, never a runtime
# shortcut or oracle).
OFFLINE_REGEX_MODULE = "rubric_regex.py"
BANNED_CALLS = {"eval", "exec", "compile", "__import__"}
BANNED_ATTRS = {"findall", "match", "search", "sub", "fullmatch"}


def _module_name(node: ast.AST) -> str:
    if isinstance(node, ast.Import):
        return ",".join(a.name for a in node.names)
    if isinstance(node, ast.ImportFrom):
        return node.module or ""
    return ""


def audit_file(path: str) -> List[Dict[str, Any]]:
    fname = os.path.basename(path)
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    out: List[Dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = _module_name(node)
            root = mod.split(".")[0]
            allow_offline_re = (fname == OFFLINE_REGEX_MODULE and root == "re")
            if (root in BANNED_IMPORTS or any(
                    m in mod.split(".") for m in BANNED_IMPORTS)) and not allow_offline_re:
                out.append({"file": fname, "line": node.lineno,
                            "kind": "regex_or_text_parser_import",
                            "detail": mod})
            if fname in NO_ORACLE and any(m == root for m in FORBIDDEN_MODULES):
                out.append({"file": fname, "line": node.lineno,
                            "kind": "hidden_oracle_or_workload_import",
                            "detail": mod})
            if fname in ("engine.py", "prompts.py", "sqlast.py") and \
                    ("sqlite3" == root):
                out.append({"file": fname, "line": node.lineno,
                            "kind": "direct_sqlite_in_runtime_module",
                            "detail": mod})
        if isinstance(node, ast.Call):
            if fname == OFFLINE_REGEX_MODULE and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "re":
                pass
            elif isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                out.append({"file": fname, "line": getattr(node, "lineno", 0),
                            "kind": "dynamic_execution_call",
                            "detail": node.func.id})
            if (fname != OFFLINE_REGEX_MODULE and
                    isinstance(node.func, ast.Attribute) and
                    node.func.attr in BANNED_ATTRS):
                out.append({"file": fname, "line": getattr(node, "lineno", 0),
                            "kind": "text_parser_call",
                            "detail": node.func.attr})
        if isinstance(node, ast.Attribute):
            if fname in NO_ORACLE and node.attr in ("hidden", "labels",
                                                    "pair_truth"):
                out.append({"file": fname, "line": getattr(node, "lineno", 0),
                            "kind": "hidden_label_attribute",
                            "detail": node.attr})
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if fname in RESTRICTED and v in HIDDEN_EXACT:
                out.append({"file": fname, "line": getattr(node, "lineno", 0),
                            "kind": "hidden_label_literal", "detail": v})
            if fname in RESTRICTED and any(
                    tok in v for tok in ("SELECT * FROM", "PRAGMA",
                                         "ground truth", "context_text",
                                         "Qwen2.5-0.5B")):
                out.append({"file": fname, "line": getattr(node, "lineno", 0),
                            "kind": "forbidden_runtime_literal",
                            "detail": v[:60]})
    return out


def audit() -> Dict[str, Any]:
    violations: List[Dict[str, Any]] = []
    files: List[str] = []
    for name in sorted(os.listdir(PACKAGE)):
        if not name.endswith(".py"):
            continue
        files.append(name)
        violations.extend(audit_file(os.path.join(PACKAGE, name)))
    engine_path = os.path.join(PACKAGE, "engine.py")
    with open(engine_path, "r", encoding="utf-8") as f:
        engine_src = f.read()
    for forbidden in ("eval_oracle", "catalog", "workload", "context_text",
                      "Qwen2.5-0.5B"):
        if forbidden in engine_src:
            violations.append({"file": "engine.py", "line": 0,
                               "kind": "forbidden_text_reference",
                               "detail": forbidden})
    return {
        "passed": not violations,
        "n_files": len(files),
        "files": files,
        "violations": violations,
        "policy": {
            "restricted_runtime_modules": sorted(RESTRICTED),
            "no_oracle_imports": sorted(NO_ORACLE),
            "banned_imports": sorted(BANNED_IMPORTS),
            "allowed_training_or_offline_side": [
                "catalog.py", "eval_oracle.py", "preflight.py", "workload.py",
                "tfidf.py", "experiments.py", "scaling.py", "telemetry.py",
                "main.py", "models.py", "stats.py", "embedding.py", "motivation.py", "negative_laws.py", "experiments.py"],
        },
    }


def main() -> int:
    result = audit()
    print(json.dumps(result, indent=1))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
