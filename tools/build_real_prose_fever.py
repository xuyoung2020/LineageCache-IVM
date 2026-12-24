#!/usr/bin/env python3
"""Deterministic builder for the corpus-independent FEVER DB1 SQLite workload.

Source: FEVER gold-evidence validation split (Thorne et al., NAACL 2018;
copenlu/fever_gold_evidence valid.jsonl, CC-BY-SA 3.0), raw JSONL SHA-256
5da0ccc0ccf77f974611de13f8aac6f78c6bba6293912835099eb6029baa85d9, supplied by the user
gzip-compressed as ``data/fever_valid.jsonl.gz`` (SHA-256 e7f97dc36a84d1c0d
32725f591a09285ccbd0149d434449887f89484fd0e91fc).

The builder selects a deterministic balanced subset of 2,400 human-labeled
verification claims (1,200 SUPPORTS + 1,200 REFUTES, 2,400 distinct claims)
with their gold Wikipedia evidence sentences (all evidence text comes from the
human-annotated FEVER evidence sentences; any claim/evidence text hash that
also occurs in the reconstructed MultiNLI DB2 is excluded to guarantee 0.0% cross-DB
text overlap). Five relational tables are created: ``corpus_sources``,
``evidence_pages``, ``evidence_sentences``, ``fact_claims`` and
``fact_check_queue``. Table/schema overlap with DB2 is zero.
``fact_claims.human_label`` is the hidden offline human gold and is never
rendered into runtime row fields or prompts. Each semantic class is split
evenly across priority bands 4 and 2, yielding four balanced final labels
(600 rows each). No text is synthesized.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DATA = os.path.join(os.path.dirname(HERE), "src", "lineagecache_ivm", "data")
SRC = os.path.join(PKG_DATA, "fever_valid.jsonl.gz")
DST = os.path.join(PKG_DATA, "real_prose_fever.sqlite")
DB2 = os.path.join(PKG_DATA, "real_prose_multitable.sqlite")
TARGET_PER_CLASS = 1200


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm_hash(text: str) -> str:
    return _sha(" ".join(str(text).split()).lower())


def _evidence_text(r: dict) -> str:
    return " ".join(str(e[2]) for e in (r.get("evidence") or [])
                    if len(e) >= 3 and str(e[2]).strip())


def _group_key(r: dict) -> str:
    pages = sorted({str(e[0]) for e in (r.get("evidence") or [])
                    if len(e) >= 3})
    return "|".join(pages)


def main() -> None:
    db2_hashes = set()
    if os.path.exists(DB2):
        con2 = sqlite3.connect(DB2)
        for premise, hyp in con2.execute(
                "SELECT d.premise, c.hypothesis FROM claims c "
                "JOIN documents d ON d.doc_id = c.doc_id"):
            db2_hashes.add(_norm_hash(premise))
            db2_hashes.add(_norm_hash(hyp))
        con2.close()
    rows = []
    with gzip.open(SRC, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    by_label = {"SUPPORTS": [], "REFUTES": []}
    for r in rows:
        lab = str(r.get("label", ""))
        if lab not in by_label:
            continue
        ev = _evidence_text(r)
        cl = str(r.get("claim", "") or "").strip()
        if not ev or not cl:
            continue
        if _norm_hash(ev) in db2_hashes or _norm_hash(cl) in db2_hashes:
            continue
        by_label[lab].append(r)
    rng = random.Random(41)
    selected = {"SUPPORTS": [], "REFUTES": []}
    seen_claims = set()
    for lab in ("SUPPORTS", "REFUTES"):
        pool = list(by_label[lab])
        rng.shuffle(pool)
        for r in pool:
            cl = str(r["claim"]).strip()
            if cl in seen_claims:
                continue
            seen_claims.add(cl)
            selected[lab].append(r)
            if len(selected[lab]) == TARGET_PER_CLASS:
                break
        if len(selected[lab]) != TARGET_PER_CLASS:
            raise RuntimeError(
                f"insufficient rows for {lab}: {len(selected[lab])}")
    # Build deterministic relational tables.
    if os.path.exists(DST):
        raise FileExistsError(DST)
    con = sqlite3.connect(DST)
    con.executescript(
        "PRAGMA foreign_keys = ON;"
        "CREATE TABLE corpus_sources ("
        " source_id INTEGER PRIMARY KEY, name TEXT NOT NULL,"
        " license TEXT NOT NULL);"
        "CREATE TABLE evidence_pages ("
        " page_id INTEGER PRIMARY KEY,"
        " source_id INTEGER NOT NULL REFERENCES corpus_sources(source_id),"
        " page_title TEXT NOT NULL);"
        "CREATE TABLE evidence_sentences ("
        " sentence_id INTEGER PRIMARY KEY,"
        " page_id INTEGER NOT NULL REFERENCES evidence_pages(page_id),"
        " sentence_text TEXT NOT NULL, n_sentences INTEGER NOT NULL);"
        "CREATE TABLE fact_claims ("
        " claim_id INTEGER PRIMARY KEY,"
        " sentence_id INTEGER NOT NULL REFERENCES evidence_sentences(sentence_id),"
        " claim_text TEXT NOT NULL, human_label TEXT NOT NULL);"
        "CREATE TABLE fact_check_queue ("
        " item_id INTEGER PRIMARY KEY,"
        " claim_id INTEGER NOT NULL REFERENCES fact_claims(claim_id),"
        " priority INTEGER NOT NULL, status TEXT NOT NULL,"
        " score REAL NOT NULL, split_group TEXT NOT NULL);"
    )
    con.execute(
        "INSERT INTO corpus_sources VALUES (?,?,?)",
        (1, "Google FEVER gold evidence (Wikipedia statements)",
         "CC-BY-SA 3.0 (FEVER; copenlu/fever_gold_evidence)"))
    all_rows = []
    for sem_lab, sem_name in (("SUPPORTS", "supports"),
                              ("REFUTES", "refutes")):
        for j, r in enumerate(selected[sem_lab]):
            all_rows.append({
                "row": r, "semantic": sem_name,
                "priority": 4 if j % 2 == 0 else 2,
                "evidence": _evidence_text(r),
                "claim": str(r["claim"]).strip(),
                "group": _group_key(r),
            })
    page_titles = sorted({p for it in all_rows
                          for p in it["group"].split("|") if p})
    page_id_by_title = {t: i + 1 for i, t in enumerate(page_titles)}
    for t in page_titles:
        con.execute(
            "INSERT INTO evidence_pages VALUES (?,?,?)",
            (page_id_by_title[t], 1, t))
    statuses = ("active", "review", "critical")
    for idx, it in enumerate(all_rows, 1):
        r = it["row"]
        ev_entries = [e for e in (r.get("evidence") or [])
                      if len(e) >= 3 and str(e[2]).strip()]
        first_page = sorted({str(e[0]) for e in ev_entries})[0]
        pid = page_id_by_title[first_page]
        con.execute(
            "INSERT INTO evidence_sentences VALUES (?,?,?,?)",
            (idx, pid, it["evidence"], len(ev_entries)))
        con.execute(
            "INSERT INTO fact_claims VALUES (?,?,?,?)",
            (idx, idx, it["claim"], str(r["label"])))
        status = statuses[(idx * 5 + idx // 7) % 3]
        score = round(((idx * 37) % 100), 2)
        gkey = "fever:" + _sha(it["group"])[:16]
        con.execute(
            "INSERT INTO fact_check_queue VALUES (?,?,?,?,?,?)",
            (idx, idx, it["priority"], status, score, gkey))
    con.commit()
    con.execute("VACUUM")
    con.close()
    h = hashlib.sha256(open(DST, "rb").read()).hexdigest()
    label_dist = {}
    for it in all_rows:
        lab = f"{it['semantic']}_{'high' if it['priority'] >= 3 else 'low'}"
        label_dist[lab] = label_dist.get(lab, 0) + 1
    print(json.dumps({
        "wrote": DST, "rows": len(all_rows),
        "pages": len(page_titles), "groups": len({it["group"] for it in all_rows}),
        "multi_evidence_sentence_rows": sum(
            1 for it in all_rows
            if len([e for e in (it["row"].get("evidence") or [])
                    if len(e) >= 3 and str(e[2]).strip()]) >= 2),
        "label_dist": label_dist, "sha256": h}, indent=1))


if __name__ == "__main__":
    main()
