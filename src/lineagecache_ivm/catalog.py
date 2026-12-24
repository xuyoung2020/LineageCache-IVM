"""Offline real multi-table SQLite discovery, ranking and deterministic splits.

Round 3 retires ``sakila_1`` completely and locks two genuine real-prose
workloads:

* ``aan_1`` (DB1, unfiltered ACL Anthology): multi-table schema
  ``Paper``/``Author``/``Author_list``/``Affiliation``/``Citation``.  All
  25,735 unique real paper titles from the FULL 26,112-paper corpus are
  eligible with NO keyword pre-filtering; a balanced subset of 1,020 entries
  per side of a world-knowledge methodological predicate (targets a specific
  non-English human language / language family vs general/English-only) is
  selected deterministically.
* ``real_prose_multitable`` (DB2): a bundled normalized multi-table SQLite
  database built from 2,400 genuine crowd-annotated MultiNLI validation pairs
  (1,200 entailment / 1,200 contradiction; no neutral).  Tables: sources,
  entities, documents, claims, triage_items.

Hidden labels live only on this offline side; every runtime SQLite table is
built from prompt-visible fields.  CPU smoke uses the deterministic synthetic
4-class fallback labelled ``simulated_cpu``; GPU paths never fall back.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import DbSpec, RowRecord, estimate_tokens
from .semantics import (AAN_LABELS, AAN_RUBRIC, CONTRAST_LABELS,
                        CONTRAST_RUBRIC, FEVER_LABELS, FEVER_RUBRIC,
                        REAL_PROSE_LABELS, REAL_PROSE_RUBRIC, SYNTH_RUBRIC,
                        aan_semantic, combine_label, contrast_semantic,
                        fever_semantic, real_prose_semantic)

REAL_ROOTS = ()  # Use the two study databases only.

SUPPORTED_ADAPTERS = ("aan_1", "real_prose_multitable",
                      "real_prose_fever")
BUNDLED_DB2 = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data", "real_prose_multitable.sqlite")
BUNDLED_FEVER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "real_prose_fever.sqlite")
MAX_PER_CLASS_DB1 = 1020
MAX_PER_CLASS_DB2 = 1020
MAX_PER_CLASS_FEVER = 1200

KNOWN_REJECTED = {
    "sakila_1": "retired_synthetic_template_workload_round3",
    "world_1": "no_supported_profile_adapter_selected",
    "baseball_1": "no_supported_profile_adapter_selected",
    "flight_4": "no_supported_profile_adapter_selected",
    "formula_1": "no_supported_profile_adapter_selected",
    "store_1": "no_supported_profile_adapter_selected",
    "chinook_1": "no_supported_profile_adapter_selected",
    "bike_1": "no_minimal_prose_profile_adapter_selected",
    "soccer_1": "no_minimal_prose_profile_adapter_selected",
    "wta_1": "no_minimal_prose_profile_adapter_selected",
    "wine_1": "too_few_distinct_text_rows_and_short_text",
    "college_2": "no_minimal_prose_profile_adapter_selected",
    "car_1": "too_few_distinct_text_rows_and_short_text",
    "flight_2": "no_minimal_prose_profile_adapter_selected",
    "college_3": "too_few_distinct_text_rows_and_short_text",
    "hr_1": "too_few_distinct_text_rows_and_short_text",
    "voter_1": "too_few_distinct_text_rows_and_short_text",
}

GENERIC_DIRS = {"database", "test_database", "db", "sqlite", "data",
                "BIRD-Interact", "spider", "bird"}


@dataclass
class Catalog:
    dbs: Dict[str, DbSpec]
    real: bool
    discovery: Dict[str, Any]

    def keys(self) -> List[str]:
        return list(self.dbs.keys())

    def dev_rows_by_db(self) -> Dict[str, List[RowRecord]]:
        return {k: v.dev_rows for k, v in self.dbs.items()}

    def stats(self) -> Dict[str, Any]:
        return {
            "real": self.real,
            "selected_real_dbs": [k for k, s in self.dbs.items() if s.real],
            "db_stats": {
                k: {
                    "path": s.path, "real": s.real,
                    "real_tables": s.real_tables, "real_joins": s.real_joins,
                    "text_sources": s.text_sources,
                    "hidden_col": s.hidden_col,
                    "hidden_kind": s.hidden_kind,
                    "label_question": s.label_question,
                    "allowed_labels": list(s.allowed_labels),
                    "positive_label": s.positive_label,
                    "rows": len(s.records),
                    "dev_rows": len(s.dev_rows),
                    "active_rows": len(s.active_rows),
                    "donor_rows": len(s.donor_rows),
                    "distinct_joined_text": s.stats.get("distinct_joined_text", 0),
                    "mean_tokens": s.stats.get("mean_tokens", 0.0),
                    "rank_score": round(s.rank_score, 3),
                    "selection_note": s.selection_note,
                    "text_stats": s.stats,
                    "schema_report": s.schema_report,
                    "dataset_sha256": s.stats.get("dataset_sha256", ""),
                    "dataset_license": s.stats.get("dataset_license", ""),
                    "dataset_source": s.stats.get("dataset_source", ""),
                } for k, s in self.dbs.items()
            },
            "discovery": self.discovery,
        }


# ---------------------------------------------------------------------------
# Low-level SQLite inspection
# ---------------------------------------------------------------------------

def _connect_ro(path: str) -> sqlite3.Connection:
    con = sqlite3.connect("file:" + path + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _sqlite_files(roots: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if not d.startswith("."))
            for fn in sorted(fns):
                if fn.startswith("._") or fn.startswith("."):
                    continue
                low = fn.lower()
                if not (low.endswith(".sqlite") or low.endswith(".db") or
                        low.endswith(".sqlite3")):
                    continue
                p = os.path.abspath(os.path.join(dp, fn))
                if p in seen:
                    continue
                try:
                    size = os.path.getsize(p)
                except OSError:
                    continue
                if size <= 4096:
                    continue
                seen.add(p)
                out.append(p)
    return sorted(out)


def _db_key_for_path(path: str) -> str:
    parent = os.path.basename(os.path.dirname(path))
    if parent and parent not in GENERIC_DIRS:
        return parent
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem


def _table_count(con: sqlite3.Connection, table: str) -> int:
    try:
        return int(con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
    except Exception:
        return 0


def inspect_sqlite_file(path: str, deep_text: bool = True) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "path": path, "basename": _db_key_for_path(path),
        "size_bytes": os.path.getsize(path),
        "tables": [], "total_rows": 0, "best_text": None,
        "n_tables": 0, "schema": {}, "nonempty_tables": 0,
    }
    try:
        con = _connect_ro(path)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    try:
        tabs = [str(r[0]) for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        info["n_tables"] = len(tabs)
        for t in sorted(tabs):
            if t.startswith("sqlite_"):
                continue
            n = _table_count(con, t)
            info["total_rows"] += n
            cols = [(str(r[1]), str(r[2] or ""))
                    for r in con.execute(f'PRAGMA table_info("{t}")')]
            if n > 0:
                info["nonempty_tables"] += 1
            info["tables"].append({"name": t, "rows": n,
                                   "n_columns": len(cols)})
            fks = []
            try:
                for r in con.execute(f'PRAGMA foreign_key_list("{t}")'):
                    fks.append({"table": str(r[2]), "from": str(r[3]),
                                "to": str(r[4])})
            except Exception:
                pass
            info["schema"][t] = {
                "rows": n, "columns": [c for c, _t in cols],
                "foreign_keys": fks,
            }
            if not deep_text or n < 100:
                continue
            for col, ctype in cols:
                up = ctype.upper()
                if not ("CHAR" in up or "TEXT" in up or "CLOB" in up):
                    continue
                try:
                    row = con.execute(
                        f'SELECT COUNT("{col}"), AVG(LENGTH(CAST("{col}" AS TEXT))), '
                        f'COUNT(DISTINCT "{col}") FROM "{t}" '
                        f'WHERE "{col}" IS NOT NULL AND '
                        f'TRIM(CAST("{col}" AS TEXT)) != \'\'').fetchone()
                except Exception:
                    continue
                nn, avg, nd = row[0], row[1], row[2]
                if not nn or not avg or not nd or nn < 100:
                    continue
                rec = {"table": t, "column": col, "rows": int(nn),
                       "mean_chars": round(float(avg), 2),
                       "distinct": int(nd),
                       "mean_tokens_est": round(float(avg) / 4.0, 2)}
                if (info["best_text"] is None or
                        rec["mean_chars"] > info["best_text"]["mean_chars"]):
                    info["best_text"] = rec
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        con.close()
    return info


# ---------------------------------------------------------------------------
# Deterministic operational runtime columns
# ---------------------------------------------------------------------------

def _make_meta(idx: int, score: Optional[float] = None,
               view_count: Optional[int] = None) -> Dict[str, Any]:
    statuses = ("active", "review", "critical")
    return {
        "score": float(score if score is not None else ((idx * 37) % 100)),
        "priority": 1 + ((idx * 7 + 3) % 5),
        "status": statuses[(idx * 5 + idx // 7) % 3],
        "updated_at": f"2024-{1 + (idx % 12):02d}-{1 + (idx % 27):02d} 08:00:00",
        "view_count": int(view_count if view_count is not None else ((idx * 17 + 5) % 1000)),
    }


def _spaced(items: Sequence[Any], k: int) -> List[Any]:
    n = len(items)
    if n <= k:
        return list(items)
    return [items[int((i + 0.5) * n / k)] for i in range(k)]


# ---------------------------------------------------------------------------
# DB1: unfiltered ACL Anthology adapter (world-knowledge language-scope
# methodological predicate)
# ---------------------------------------------------------------------------

def _adapter_aan(path: str) -> Optional[DbSpec]:
    con = _connect_ro(path)
    try:
        tabs = {str(r[0]) for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        need = {"Paper", "Author", "Author_list", "Affiliation"}
        if not need.issubset(tabs):
            return None
        authors: Dict[str, str] = {}
        for r in con.execute("SELECT author_id, name FROM Author"):
            nm = str(r["name"] or "").strip()
            if nm:
                authors[str(r["author_id"])] = nm
        affs: Dict[str, Tuple[str, str]] = {}
        for r in con.execute(
                "SELECT affiliation_id, name, address FROM Affiliation"):
            affs[str(r["affiliation_id"])] = (
                str(r["name"] or "").strip(), str(r["address"] or "").strip())
        links: Dict[str, List[Tuple[str, str]]] = {}
        for r in con.execute(
                "SELECT paper_id, author_id, affiliation_id FROM Author_list "
                "WHERE paper_id IS NOT NULL"):
            links.setdefault(str(r["paper_id"]), []).append(
                (str(r["author_id"]), str(r["affiliation_id"] or "")))
        received: Dict[str, int] = {}
        try:
            for r in con.execute(
                    "SELECT cited_paper_id, COUNT(*) FROM Citation "
                    "GROUP BY cited_paper_id"):
                received[str(r[0])] = int(r[1])
        except Exception:
            pass
        refs: Dict[str, int] = {}
        try:
            for r in con.execute(
                    "SELECT paper_id, COUNT(*) FROM Citation GROUP BY paper_id"):
                refs[str(r[0])] = int(r[1])
        except Exception:
            pass
        # Sample from the FULL corpus WITHOUT keyword pre-filtering; dedup by
        # normalized title while preserving corpus order.
        entries: List[Dict[str, Any]] = []
        seen_titles = set()
        for r in con.execute(
                "SELECT paper_id, title, venue, year FROM Paper "
                "ORDER BY paper_id"):
            pid = str(r["paper_id"])
            title = str(r["title"] or "").strip()
            if not title or pid not in links:
                continue
            tkey = " ".join(title.lower().split())
            if tkey in seen_titles:
                continue
            seen_titles.add(tkey)
            entries.append({
                "paper_id": pid, "title": title,
                "venue": str(r["venue"] or "").strip(),
                "year": r["year"] or "",
            })
        if len(entries) < 1000:
            return None
        for item in entries:
            item["semantic"] = aan_semantic(item["title"])
        by_sem: Dict[str, List[Dict[str, Any]]] = {}
        for item in entries:
            by_sem.setdefault(item["semantic"], []).append(item)
        if len(by_sem) < 2:
            return None
        n_each = min(MAX_PER_CLASS_DB1,
                     *(len(v) for v in by_sem.values()))
        if n_each < 120:
            return None
        rng = random.Random(41)
        selected: List[Dict[str, Any]] = []
        for sem in sorted(by_sem.keys()):
            pool = list(by_sem[sem])
            rng.shuffle(pool)
            take = sorted(pool[:n_each], key=lambda x: x["paper_id"])
            for j, item in enumerate(take):
                item["priority"] = 4 if (j % 2 == 0) else 2
                selected.append(item)
        selected.sort(key=lambda x: (x["paper_id"]))
        records: List[RowRecord] = []
        for idx, item in enumerate(selected):
            pid = item["paper_id"]
            lk = links.get(pid, [])
            anames: List[str] = []
            aff_ids: List[str] = []
            for aid, afid in lk:
                nm = authors.get(aid, "")
                if nm and nm not in anames:
                    anames.append(nm)
                if afid and afid not in aff_ids:
                    aff_ids.append(afid)
            aff_parts = []
            for afid in aff_ids[:1]:
                an, aa = affs.get(afid, ("", ""))
                if an:
                    aff_parts.append(an)
                if aa:
                    aff_parts.append(aa)
            aff_txt = ", ".join(aff_parts) if aff_parts else "unknown"
            rid = idx + 1
            n_ref = int(refs.get(pid, 0))
            n_recv = int(received.get(pid, 0))
            meta = _make_meta(rid - 1, score=float(n_recv % 100),
                              view_count=n_ref)
            meta["priority"] = int(item.get("priority", 2))
            sem = item["semantic"]
            label = combine_label(sem, meta["priority"])
            text2 = (
                f"venue={item['venue']}; year={item['year']}; "
                f"authors={' ; '.join(anames[:2])}; affiliation={aff_txt}"
            )
            detail_text = f"citations_received={n_recv}; references={n_ref}"
            records.append(RowRecord(
                db_key="aan_1", rid=rid, text=item["title"], text2=text2,
                detail_text=detail_text, label=label,
                hidden={"semantic": sem, "paper_id": pid,
                        "split_group": f"paper:{pid}"},
                meta=meta, source_pk=pid, real=True, semantic_class=sem))
        if len(records) < 400:
            return None
        spec = DbSpec(
            key="aan_1", real=True, path=path,
            real_tables=["Paper", "Author", "Author_list", "Affiliation",
                         "Citation"],
            real_joins=[
                "Author_list.paper_id -> Paper.paper_id",
                "Author_list.author_id -> Author.author_id",
                "Author_list.affiliation_id -> Affiliation.affiliation_id",
                "Citation.paper_id -> Paper.paper_id",
                "Citation.cited_paper_id -> Paper.paper_id",
            ],
            text_sources=["Paper.title", "Paper.venue", "Author.name",
                          "Affiliation.name", "Affiliation.address"],
            hidden_col="offline.title_language_target + items.priority",
            hidden_kind="acl_unfiltered_language_scope_4class_xor",
            label_question=AAN_RUBRIC,
            unit_name="paper record",
            predicate_phrase="assigned the current rubric label",
            allowed_labels=AAN_LABELS, positive_label=AAN_LABELS[0],
            records=records)
        spec = _finalize(spec, seed=41, stratified=True)
        spec.stats["dataset_source"] = "ACL Anthology aan_1.sqlite (unfiltered)"
        spec.stats["dataset_license"] = "ACL Anthology public data"
        spec.stats["dataset_sha256"] = _file_sha256(path)
        spec.stats["workload_name"] = "aan_1_unfiltered"
        spec.stats["full_corpus_unique_titles"] = len(entries)
        spec.stats["sampled_per_class"] = int(n_each)
        spec.selection_note = ("unfiltered ACL Anthology titles; balanced "
                               "world-knowledge language-scope predicate")
        return spec
    finally:
        con.close()


# ---------------------------------------------------------------------------
# DB2: bundled real-prose multi-table SQLite (MultiNLI entail/contradict)
# ---------------------------------------------------------------------------

def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def _adapter_real_prose(path: str) -> Optional[DbSpec]:
    if not os.path.exists(path):
        return None
    con = _connect_ro(path)
    try:
        tabs = {str(r[0]) for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        need = {"sources", "entities", "documents", "claims", "triage_items"}
        if not need.issubset(tabs):
            return None
        sources = {str(r["source_id"]): (str(r["name"]), str(r["genre"]))
                   for r in con.execute(
                       "SELECT source_id, name, genre FROM sources")}
        entities = {str(r["entity_id"]): (str(r["name"]), str(r["kind"]))
                    for r in con.execute(
                        "SELECT entity_id, name, kind FROM entities")}
        items_by_claim = {}
        for r in con.execute(
                "SELECT claim_id, priority, status, category, score "
                "FROM triage_items ORDER BY item_id"):
            items_by_claim[str(r["claim_id"])] = {
                "priority": int(r["priority"]),
                "status": str(r["status"]),
                "category": str(r["category"]),
                "score": float(r["score"]),
            }
        rows = []
        for r in con.execute(
                "SELECT c.claim_id, c.doc_id, c.pair_id, c.hypothesis, "
                "c.human_label, d.premise, d.source_id, d.entity_id "
                "FROM claims c JOIN documents d ON d.doc_id = c.doc_id "
                "ORDER BY c.claim_id"):
            cid = str(r["claim_id"])
            sem = real_prose_semantic(r["human_label"])
            if not sem:
                continue
            rows.append({
                "claim_id": cid, "pair_id": str(r["pair_id"]),
                "premise": str(r["premise"] or ""),
                "hypothesis": str(r["hypothesis"] or ""),
                "semantic": sem,
                "source": sources.get(str(r["source_id"]), ("unknown", "unknown")),
                "entity": entities.get(str(r["entity_id"]), ("unknown", "unknown")),
                "item": items_by_claim.get(cid, {
                    "priority": 2, "status": "active", "category": sem,
                    "score": 0.0}),
            })
        by_sem: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            by_sem.setdefault(row["semantic"], []).append(row)
        if len(by_sem) < 2:
            return None
        n_each = min(MAX_PER_CLASS_DB2,
                     *(len(v) for v in by_sem.values()))
        if n_each < 120:
            return None
        rng = random.Random(41)
        selected: List[Dict[str, Any]] = []
        for sem in sorted(by_sem.keys()):
            pool = list(by_sem[sem])
            rng.shuffle(pool)
            take = sorted(pool[:n_each], key=lambda x: int(x["claim_id"]))
            for j, item in enumerate(take):
                item["priority"] = 4 if (j % 2 == 0) else 2
                selected.append(item)
        selected.sort(key=lambda x: int(x["claim_id"]))
        records: List[RowRecord] = []
        for idx, item in enumerate(selected):
            rid = idx + 1
            sem = item["semantic"]
            prio = int(item.get("priority", 2))
            meta = _make_meta(rid - 1, score=float(item["item"].get("score", 0.0)))
            meta["priority"] = prio
            meta["status"] = str(item["item"].get("status", "active"))
            label = combine_label(sem, prio)
            src_name, genre = item["source"]
            text = (f"Context: {item['premise']} "
                    f"Claim: {item['hypothesis']}")
            text2 = f"source={src_name}; genre={genre}"
            detail_text = f"claim_id={item['claim_id']}"
            records.append(RowRecord(
                db_key="real_prose_multitable", rid=rid, text=text,
                text2=text2, detail_text=detail_text, label=label,
                hidden={"semantic": sem, "pair_id": item["pair_id"],
                        "split_group": f"claim:{item['pair_id']}"},
                meta=meta, source_pk=item["pair_id"], real=True,
                semantic_class=sem))
        if len(records) < 400:
            return None
        spec = DbSpec(
            key="real_prose_multitable", real=True, path=path,
            real_tables=["sources", "entities", "documents", "claims",
                         "triage_items"],
            real_joins=[
                "documents.source_id -> sources.source_id",
                "documents.entity_id -> entities.entity_id",
                "claims.doc_id -> documents.doc_id",
                "triage_items.claim_id -> claims.claim_id",
            ],
            text_sources=["claims.hypothesis", "documents.premise",
                          "sources.name"],
            hidden_col="claims.human_label + triage_items.priority",
            hidden_kind="multinli_entail_contradict_4class_xor",
            label_question=REAL_PROSE_RUBRIC,
            unit_name="inference record",
            predicate_phrase="assigned the current rubric label",
            allowed_labels=REAL_PROSE_LABELS,
            positive_label=REAL_PROSE_LABELS[0],
            records=records)
        spec = _finalize(spec, seed=41, stratified=True)
        spec.stats["dataset_source"] = (
            "MultiNLI validation_matched (human NLI labels; entail/contradict)")
        spec.stats["dataset_license"] = (
            "MultiNLI permissive OANC/CC-BY/CC-BY-SA terms")
        spec.stats["dataset_sha256"] = _file_sha256(path)
        spec.stats["full_corpus_rows"] = len(rows)
        spec.stats["sampled_per_class"] = int(n_each)
        spec.selection_note = ("bundled real human-labeled NLI prose subset; "
                               "balanced entail/contradict")
        return spec
    finally:
        con.close()


# ---------------------------------------------------------------------------
# DB1: bundled corpus-independent FEVER multi-table SQLite (claim
# verification over real Wikipedia evidence sentences)
# ---------------------------------------------------------------------------

def _adapter_real_prose_fever(path: str) -> Optional[DbSpec]:
    if not os.path.exists(path):
        return None
    con = _connect_ro(path)
    try:
        tabs = {str(r[0]) for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        need = {"corpus_sources", "evidence_pages", "evidence_sentences",
                "fact_claims", "fact_check_queue"}
        if not need.issubset(tabs):
            return None
        sources = {str(r["source_id"]): (str(r["name"]), str(r["license"]))
                   for r in con.execute(
                       "SELECT source_id, name, license FROM corpus_sources")}
        pages = {str(r["page_id"]): (str(r["page_title"]),
                                     str(r["source_id"]))
                 for r in con.execute(
                     "SELECT page_id, page_title, source_id "
                     "FROM evidence_pages")}
        sentences = {}
        for r in con.execute(
                "SELECT sentence_id, page_id, sentence_text, n_sentences "
                "FROM evidence_sentences"):
            sentences[str(r["sentence_id"])] = {
                "page_id": str(r["page_id"]),
                "text": str(r["sentence_text"] or ""),
                "n_sentences": int(r["n_sentences"]),
            }
        items_by_q = {}
        for r in con.execute(
                "SELECT claim_id, priority, status, score, split_group "
                "FROM fact_check_queue "
                "ORDER BY item_id"):
            items_by_q[str(r["claim_id"])] = {
                "priority": int(r["priority"]),
                "status": str(r["status"]),
                "score": float(r["score"]),
                "split_group": str(r["split_group"] or ""),
            }
        rows: List[Dict[str, Any]] = []
        for r in con.execute(
                "SELECT c.claim_id, c.claim_text, c.human_label, "
                "c.sentence_id, s.page_id, s.sentence_text, s.n_sentences, "
                "p.page_title, p.source_id "
                "FROM fact_claims c "
                "JOIN evidence_sentences s ON s.sentence_id = c.sentence_id "
                "JOIN evidence_pages p ON p.page_id = s.page_id "
                "ORDER BY c.claim_id"):
            qid = str(r["claim_id"])
            sem = fever_semantic(r["human_label"])
            if not sem:
                continue
            page = pages.get(str(r["page_id"]), ("unknown", "unknown"))
            source = sources.get(str(r["source_id"]),
                                 ("FEVER gold evidence", "CC-BY-SA 3.0"))
            item = items_by_q.get(qid, {
                "priority": 2, "status": "active", "score": 0.0,
                "split_group": ""})
            rows.append({
                "claim_id": qid,
                "claim": str(r["claim_text"] or ""),
                "evidence": str(r["sentence_text"] or ""),
                "page_title": page[0],
                "source": source,
                "semantic": sem,
                "split_group": item.get("split_group") or f"claim:{qid}",
                "item": item,
            })
        by_sem: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            by_sem.setdefault(row["semantic"], []).append(row)
        if len(by_sem) < 2:
            return None
        n_each = min(MAX_PER_CLASS_FEVER, *(len(v) for v in by_sem.values()))
        if n_each < 120:
            return None
        rng = random.Random(41)
        selected: List[Dict[str, Any]] = []
        for sem in sorted(by_sem.keys()):
            pool = list(by_sem[sem])
            rng.shuffle(pool)
            selected.extend(sorted(pool[:n_each],
                                   key=lambda x: int(x["claim_id"])))
        selected.sort(key=lambda x: int(x["claim_id"]))
        records: List[RowRecord] = []
        for idx, item in enumerate(selected):
            rid = idx + 1
            sem = item["semantic"]
            prio = int(item["item"].get("priority", 2))
            meta = _make_meta(rid - 1,
                              score=float(item["item"].get("score", 0.0)))
            meta["priority"] = prio
            meta["status"] = str(item["item"].get("status", "active"))
            label = combine_label(sem, prio)
            text = (f"Evidence: {item['evidence']} "
                    f"Claim: {item['claim']}")
            text2 = (f"source={item['source'][0]}; "
                     f"page={item['page_title']}")
            detail_text = f"claim_id={item['claim_id']}"
            records.append(RowRecord(
                db_key="real_prose_fever", rid=rid, text=text,
                text2=text2, detail_text=detail_text, label=label,
                hidden={"semantic": sem,
                        "split_group": item["split_group"]},
                meta=meta, source_pk=f"fever-{item['claim_id']}", real=True,
                semantic_class=sem))
        if len(records) < 400:
            return None
        spec = DbSpec(
            key="real_prose_fever", real=True, path=path,
            real_tables=["corpus_sources", "evidence_pages",
                         "evidence_sentences", "fact_claims",
                         "fact_check_queue"],
            real_joins=[
                "evidence_pages.source_id -> corpus_sources.source_id",
                "evidence_sentences.page_id -> evidence_pages.page_id",
                "fact_claims.sentence_id -> evidence_sentences.sentence_id",
                "fact_check_queue.claim_id -> fact_claims.claim_id",
            ],
            text_sources=["evidence_sentences.sentence_text",
                          "fact_claims.claim_text",
                          "evidence_pages.page_title"],
            hidden_col="fact_claims.human_label + fact_check_queue.priority",
            hidden_kind="fever_supports_refutes_4class_xor",
            label_question=FEVER_RUBRIC,
            unit_name="fact-verification item",
            predicate_phrase="assigned the current rubric label",
            allowed_labels=FEVER_LABELS,
            positive_label=FEVER_LABELS[0],
            records=records)
        spec = _finalize(spec, seed=41, stratified=True)
        spec.stats["dataset_source"] = (
            "FEVER gold evidence validation split (human SUPPORTS/REFUTES "
            "claims with Wikipedia evidence sentences; CC-BY-SA 3.0)")
        spec.stats["dataset_license"] = "CC-BY-SA 3.0 (FEVER gold evidence)"
        spec.stats["dataset_sha256"] = _file_sha256(path)
        spec.stats["full_corpus_rows"] = len(rows)
        spec.stats["sampled_per_class"] = int(n_each)
        spec.selection_note = ("bundled corpus-independent FEVER 5-table "
                               "claim-verification corpus")
        return spec
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Deterministic group-aware stratified split (dev-41 / active / donor)
# ---------------------------------------------------------------------------

def _split_stats(spec: DbSpec) -> Dict[str, Any]:
    def dist(rows: List[RowRecord]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in rows:
            out[str(r.label)] = out.get(str(r.label), 0) + 1
        return out

    def sem_dist(rows: List[RowRecord]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in rows:
            k = str(r.hidden.get("semantic", "") or r.semantic_class)
            out[k] = out.get(k, 0) + 1
        return out

    def max_share(d: Dict[str, int], n: int) -> float:
        return max(d.values()) / float(max(1, n)) if d else 0.0

    joined = [" ".join(x for x in (r.text, r.text2, r.detail_text) if x)
              for r in spec.records]
    tokens = sorted(estimate_tokens(t) for t in joined)
    active_dist = dist(spec.active_rows)
    active_sem = sem_dist(spec.active_rows)
    dev_dist = dist(spec.dev_rows)
    dev_sem = sem_dist(spec.dev_rows)
    spec.stats = {
        "rows": len(spec.records),
        "distinct_joined_text": len(set(joined)),
        "mean_tokens": round(sum(tokens) / max(1, len(tokens)), 2),
        "p50_tokens": int(tokens[min(len(tokens) - 1, int(0.5 * len(tokens)))]) if tokens else 0,
        "p95_tokens": int(tokens[min(len(tokens) - 1, int(0.95 * len(tokens)))]) if tokens else 0,
        "min_tokens": int(tokens[0]) if tokens else 0,
        "max_tokens": int(tokens[-1]) if tokens else 0,
        "label_dist": dist(spec.records),
        "semantic_dist": sem_dist(spec.records),
        "dev_rows": len(spec.dev_rows), "active_rows": len(spec.active_rows),
        "donor_rows": len(spec.donor_rows),
        "dev_label_dist": dev_dist,
        "dev_semantic_dist": dev_sem,
        "active_label_dist": active_dist,
        "active_semantic_dist": active_sem,
        "dev_max_class_share": round(float(max_share(dev_dist, len(spec.dev_rows))), 6),
        "active_max_class_share": round(float(max_share(active_dist, len(spec.active_rows))), 6),
        "dev_binary_semantic_share_min": round(
            min((v / max(1, len(spec.dev_rows)) for v in dev_sem.values()), default=0.0), 6),
        "active_binary_semantic_share_min": round(
            min((v / max(1, len(spec.active_rows)) for v in active_sem.values()), default=0.0), 6),
        "donor_label_dist": dist(spec.donor_rows),
    }
    return spec.stats


def _finalize(spec: DbSpec, seed: int = 41,
              stratified: bool = True) -> DbSpec:
    rows = sorted(spec.records, key=lambda r: int(r.rid))
    groups: Dict[str, List[RowRecord]] = {}
    for r in rows:
        g = str(r.hidden.get("split_group") or r.source_pk or r.rid)
        groups.setdefault(g, []).append(r)
    gsemantic: Dict[str, str] = {}
    for g, rs in groups.items():
        sem = str(rs[0].hidden.get("semantic", "") or rs[0].semantic_class)
        gsemantic[g] = sem
    rng = random.Random(seed)
    dev_groups: List[str] = []
    donor_groups: List[str] = []
    active_groups: List[str] = []
    if stratified:
        by_sem: Dict[str, List[str]] = {}
        for g in groups:
            by_sem.setdefault(gsemantic.get(g, ""), []).append(g)
        for sem in sorted(by_sem.keys()):
            gl = sorted(by_sem[sem])
            rng.shuffle(gl)
            n = len(gl)
            n_dev = max(1, int(round(0.20 * n))) if n >= 3 else 0
            n_donor = max(1, int(round(0.20 * n))) if n >= 3 else 0
            if n_dev + n_donor >= n:
                n_dev = max(0, n // 5)
                n_donor = max(0, n // 5)
            dev_groups.extend(gl[:n_dev])
            donor_groups.extend(gl[n_dev:n_dev + n_donor])
            active_groups.extend(gl[n_dev + n_donor:])
    else:
        gkeys = sorted(groups.keys())
        rng.shuffle(gkeys)
        n_groups = len(gkeys)
        n_dev_g = max(1, int(round(0.20 * n_groups)))
        n_donor_g = max(1, int(round(0.20 * n_groups)))
        if n_dev_g + n_donor_g >= n_groups:
            n_dev_g = max(1, n_groups // 5)
            n_donor_g = max(1, n_groups // 5)
        dev_groups = gkeys[:n_dev_g]
        donor_groups = gkeys[n_dev_g:n_dev_g + n_donor_g]
        active_groups = gkeys[n_dev_g + n_donor_g:]
    spec.dev_rows = sorted([r for g in dev_groups for r in groups[g]],
                           key=lambda r: int(r.rid))
    spec.active_rows = sorted([r for g in active_groups for r in groups[g]],
                              key=lambda r: int(r.rid))
    spec.donor_rows = sorted([r for g in donor_groups for r in groups[g]],
                             key=lambda r: int(r.rid))
    _split_stats(spec)
    spec.rank_score = (
        float(spec.stats["mean_tokens"]) * (len(spec.records) ** 0.5) / 100.0
        + 10.0 * len(spec.real_joins) / 4.0
        + 5.0 * (1 if len(spec.real_tables) >= 2 else 0)
        + 2.0 * float(spec.stats["distinct_joined_text"] >= 400))
    return spec


# ---------------------------------------------------------------------------
# Synthetic 4-class fallback (CPU smoke only, labelled simulated_cpu)
# ---------------------------------------------------------------------------

_SYN_WORDS = [
    "north", "harbor", "summit", "valley", "river", "copper", "silver",
    "stone", "field", "forest", "lake", "ridge", "meadow", "creek", "grove",
    "pine", "cedar", "amber", "coral", "frost", "golden", "hazel", "iron",
    "jade", "linden", "moon", "noble", "opal", "pearl", "quartz", "redwood",
    "sage", "terra", "umber", "violet", "willow", "zephyr", "canyon",
    "desert", "island", "mesa", "plain", "plateau", "prairie", "shore",
]


def _synth_local_text(rng: random.Random, n_words: int) -> str:
    words = [_SYN_WORDS[rng.randrange(len(_SYN_WORDS))] for _ in range(n_words)]
    return " ".join(words).capitalize()


def _synth_spec(key: str, unit: str, n: int = 600, seed: int = 41) -> DbSpec:
    rng = random.Random(seed + (0 if "alpha" in key else 7))
    labels = ("class_a_high", "class_a_low", "class_b_high", "class_b_low")
    records: List[RowRecord] = []
    for i in range(1, n + 1):
        sem = "class_a" if (i % 2 == 0) else "class_b"
        text = _synth_local_text(rng, 10)
        text2 = _synth_local_text(rng, 6)
        detail = _synth_local_text(rng, 12)
        meta = _make_meta(i - 1)
        meta["priority"] = 4 if ((i // 2) % 2 == 0) else 2
        label = combine_label(sem, meta["priority"])
        records.append(RowRecord(
            db_key=key, rid=i, text=text, text2=text2, detail_text=detail,
            label=label,
            hidden={"semantic": sem, "raw_country": "syn",
                    "split_group": f"synth:{i}"},
            meta=meta, source_pk=f"syn-{i}", real=False,
            semantic_class=sem))
    spec = DbSpec(
        key=key, real=False, path="<synthetic>",
        real_tables=["items", "details"],
        real_joins=["details.rid -> items.rid"],
        text_sources=["items.text", "items.text2", "details.detail_text"],
        hidden_col="offline.synthetic_semantic + items.priority",
        hidden_kind="synthetic_4class_xor",
        label_question=SYNTH_RUBRIC,
        unit_name=unit, predicate_phrase="assigned the current rubric label",
        allowed_labels=labels, positive_label=labels[0],
        records=records)
    return _finalize(spec, seed=41)


def _synth_catalog(seed: int = 41, n: int = 600) -> Catalog:
    dbs = {
        "synth_alpha": _synth_spec("synth_alpha", "record", n, seed),
        "synth_beta": _synth_spec("synth_beta", "record", n, seed + 7),
    }
    return Catalog(dbs, real=False, discovery={
        "mode": "synthetic_fallback",
        "roots": list(REAL_ROOTS),
        "reason": "no real local multi-table SQLite catalog found (CPU smoke only)",
        "downloads": 0, "scanned": 0, "scanned_paths": [],
        "found_candidates": [], "candidates_ranked": [],
        "selected_before_preflight": [], "rejected_count": 0, "rejected": [],
        "empty_dbs": 0, "dedup_selected": {},
        "bundled_real_prose_multitable": {},
        "bundled_real_prose_fever": {},
    })


# ---------------------------------------------------------------------------
# Public discovery entry point
# ---------------------------------------------------------------------------

def _adapter_dispatch(key: str, path: str) -> Optional[DbSpec]:
    if key == "aan_1":
        return _adapter_aan(path)
    if key == "real_prose_multitable":
        return _adapter_real_prose(path)
    if key == "real_prose_fever":
        return _adapter_real_prose_fever(path)
    return None


def discover(allow_fallback: bool = True, roots: Optional[Sequence[str]] = None,
             max_candidates: int = 3) -> Catalog:
    roots = tuple(roots or REAL_ROOTS)
    files = _sqlite_files(roots)
    rejected: List[Dict[str, Any]] = []
    scanned_paths: List[Dict[str, Any]] = []
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for path in files:
        info = inspect_sqlite_file(path)
        key = _db_key_for_path(path)
        by_key.setdefault(key, []).append(info)

    dedup_selected: Dict[str, Any] = {}
    candidate_specs: Dict[str, DbSpec] = {}
    candidate_meta: List[Dict[str, Any]] = []
    for key in sorted(by_key.keys()):
        variants = by_key[key]
        def rank(info: Dict[str, Any]) -> Tuple[Any, ...]:
            best = info.get("best_text") or {}
            return (1 if int(info.get("total_rows", 0)) > 0 else 0,
                    int(info.get("total_rows", 0)),
                    int(info.get("nonempty_tables", 0)),
                    float(best.get("mean_chars", 0.0)) if isinstance(best, dict) else 0.0,
                    int(info.get("size_bytes", 0)))
        best_info = max(variants, key=rank)
        best_path = str(best_info["path"])
        dedup_selected[key] = {
            "chosen_path": best_path,
            "total_rows": int(best_info.get("total_rows", 0)),
            "nonempty_tables": int(best_info.get("nonempty_tables", 0)),
            "best_text": best_info.get("best_text"),
            "variants_considered": [
                {"path": str(v["path"]),
                 "total_rows": int(v.get("total_rows", 0)),
                 "nonempty_tables": int(v.get("nonempty_tables", 0)),
                 "size_bytes": int(v.get("size_bytes", 0))}
                for v in sorted(variants, key=lambda x: str(x["path"]))],
        }
        for info in sorted(variants, key=lambda x: str(x["path"])):
            path = str(info["path"])
            best = info.get("best_text")
            sp = {
                "path": path, "basename": key,
                "size_bytes": info.get("size_bytes", 0),
                "n_tables": info.get("n_tables", 0),
                "nonempty_tables": info.get("nonempty_tables", 0),
                "total_rows": info.get("total_rows", 0),
                "best_text": best,
                "error": info.get("error", ""),
            }
            if path != best_path:
                sp["duplicate_of"] = best_path
                scanned_paths.append(sp)
                rejected.append({
                    "path": path, "basename": key,
                    "reason": ("duplicate_copy_all_tables_empty"
                               if int(best_info.get("total_rows", 0)) == 0
                               else "duplicate_copy_of_selected_path"),
                    "duplicate_of": best_path,
                    "total_rows": int(info.get("total_rows", 0)),
                    "best_text": best,
                })
                continue
            scanned_paths.append(sp)
            if key in ("real_prose_multitable", "real_prose_fever"):
                continue  # bundled DB handled below
            if key in ("aan_1",):
                if int(best_info.get("total_rows", 0)) < 400:
                    rejected.append({
                        "path": path, "basename": key,
                        "reason": "total_rows_below_400",
                        "n_tables": best_info.get("n_tables", 0),
                        "total_rows": best_info.get("total_rows", 0),
                        "best_text": best,
                        "schema": best_info.get("schema", {}),
                    })
                    continue
                try:
                    spec = _adapter_dispatch(key, path)
                except Exception as exc:
                    spec = None
                    best_info["adapter_error"] = f"{type(exc).__name__}: {exc}"
                if spec is None:
                    rejected.append({
                        "path": path, "basename": key,
                        "reason": best_info.get("adapter_error",
                                                "adapter_criteria_not_met"),
                        "n_tables": best_info.get("n_tables", 0),
                        "total_rows": best_info.get("total_rows", 0),
                        "best_text": best,
                        "schema": best_info.get("schema", {}),
                    })
                    continue
                spec.schema_report = best_info.get("schema", {})
                candidate_specs[key] = spec
                candidate_meta.append({
                    "key": key, "path": path,
                    "rows": len(spec.records),
                    "distinct_joined_text": spec.stats["distinct_joined_text"],
                    "mean_tokens": spec.stats["mean_tokens"],
                    "rank_score": round(spec.rank_score, 3),
                    "real_tables": spec.real_tables,
                    "real_joins": spec.real_joins,
                    "hidden_col": spec.hidden_col,
                    "text_stats": spec.stats,
                    "dataset_sha256": spec.stats.get("dataset_sha256", ""),
                })
            else:
                if best_info.get("error"):
                    reason = "sqlite_inspect_error"
                elif int(best_info.get("total_rows", 0)) == 0:
                    reason = "all_tables_empty"
                elif int(best_info.get("total_rows", 0)) < 400:
                    reason = "total_rows_below_400"
                elif key in KNOWN_REJECTED:
                    reason = KNOWN_REJECTED[key]
                else:
                    reason = "no_supported_profile_adapter"
                rejected.append({
                    "path": path, "basename": key, "reason": reason,
                    "n_tables": best_info.get("n_tables", 0),
                    "nonempty_tables": best_info.get("nonempty_tables", 0),
                    "total_rows": best_info.get("total_rows", 0),
                    "best_text": best,
                    "schema": (best_info.get("schema", {})
                               if best_info.get("nonempty_tables", 0) > 0 else {}),
                })

    # Bundled DB2 is always discovered offline (no network).
    bundled_info: Dict[str, Any] = {}
    if os.path.exists(BUNDLED_DB2):
        try:
            spec2 = _adapter_real_prose(BUNDLED_DB2)
        except Exception as exc:
            spec2 = None
            bundled_info["adapter_error"] = f"{type(exc).__name__}: {exc}"
        if spec2 is not None:
            candidate_specs["real_prose_multitable"] = spec2
            bundled_info = {
                "path": BUNDLED_DB2,
                "rows": len(spec2.records),
                "full_corpus_rows": spec2.stats.get("full_corpus_rows", 0),
                "sampled_per_class": spec2.stats.get("sampled_per_class", 0),
                "sha256": spec2.stats.get("dataset_sha256", ""),
                "license": spec2.stats.get("dataset_license", ""),
                "source": spec2.stats.get("dataset_source", ""),
            }
            candidate_meta.append({
                "key": "real_prose_multitable", "path": BUNDLED_DB2,
                "rows": len(spec2.records),
                "distinct_joined_text": spec2.stats["distinct_joined_text"],
                "mean_tokens": spec2.stats["mean_tokens"],
                "rank_score": 9999.0,
                "real_tables": spec2.real_tables,
                "real_joins": spec2.real_joins,
                "hidden_col": spec2.hidden_col,
                "text_stats": spec2.stats,
                "dataset_sha256": spec2.stats.get("dataset_sha256", ""),
            })
    # Bundled DB1 (FEVER) is always discovered offline.
    bundled_fever_info: Dict[str, Any] = {}
    if os.path.exists(BUNDLED_FEVER):
        try:
            specc = _adapter_real_prose_fever(BUNDLED_FEVER)
        except Exception as exc:
            specc = None
            bundled_fever_info["adapter_error"] = f"{type(exc).__name__}: {exc}"
        if specc is not None:
            candidate_specs["real_prose_fever"] = specc
            bundled_fever_info = {
                "path": BUNDLED_FEVER,
                "rows": len(specc.records),
                "full_corpus_rows": specc.stats.get("full_corpus_rows", 0),
                "sampled_per_class": specc.stats.get("sampled_per_class", 0),
                "sha256": specc.stats.get("dataset_sha256", ""),
                "license": specc.stats.get("dataset_license", ""),
                "source": specc.stats.get("dataset_source", ""),
            }
            candidate_meta.append({
                "key": "real_prose_fever", "path": BUNDLED_FEVER,
                "rows": len(specc.records),
                "distinct_joined_text": specc.stats["distinct_joined_text"],
                "mean_tokens": specc.stats["mean_tokens"],
                "rank_score": 9999.0,
                "real_tables": specc.real_tables,
                "real_joins": specc.real_joins,
                "hidden_col": specc.hidden_col,
                "text_stats": specc.stats,
                "dataset_sha256": specc.stats.get("dataset_sha256", ""),
            })
    ranked = sorted(candidate_meta, key=lambda x: (-x["rank_score"], x["key"]))
    ranked = ranked[:max_candidates]
    selected: Dict[str, DbSpec] = {}
    for meta in ranked:
        selected[meta["key"]] = candidate_specs[meta["key"]]
    discovery = {
        "mode": "real_offline",
        "roots": list(roots),
        "scanned": len(files),
        "scanned_paths": scanned_paths,
        "dedup_selected": dedup_selected,
        "found_candidates": candidate_meta,
        "candidates_ranked": ranked,
        "selected_before_preflight": [m["key"] for m in ranked],
        "rejected_count": len(rejected),
        "rejected": rejected,
        "downloads": 0,
        "empty_dbs": sum(1 for x in rejected if x.get("reason") == "all_tables_empty"),
        "bundled_real_prose_multitable": bundled_info,
        "bundled_real_prose_fever": bundled_fever_info,
    }
    if len(selected) >= 2:
        # Deterministic order: DB1 first, DB2 second.
        ordered = {}
        for k in ("real_prose_fever", "real_prose_multitable", "aan_1"):
            if k in selected:
                ordered[k] = selected[k]
        for k, v in selected.items():
            if k not in ordered:
                ordered[k] = v
        return Catalog(ordered, real=True, discovery=discovery)
    if not allow_fallback:
        raise RuntimeError(
            "fewer than 2 real multi-table workloads available (need aan_1 "
            "sqlite + bundled real_prose_multitable); rejected="
            + json.dumps(rejected[:200], indent=1)[:4000])
    cat = _synth_catalog(41)
    cat.discovery = discovery
    return cat
