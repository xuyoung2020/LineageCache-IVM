"""Deterministic SQL AST and DML statements for LineageCache-SQL.

This module parses only the controlled parameterized SQL templates generated
by the workload, and builds the DML statements executed by the runtime SQLite
wrapper.  It never parses natural-language row text and contains no regex.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class QueryPlan:
    sql: str
    tables: Dict[str, str]                  # alias -> real table name
    projections: List[Tuple[str, str, str]]  # (table, column, output_alias)
    projected_columns: Dict[str, List[str]]
    join_edges: List[Tuple[str, str, str, str]]  # (t1,c1,t2,c2)
    predicate_alias: str
    predicate_column: str
    predicate_param: str
    order_columns: List[Tuple[str, str, str]]  # (table, column, direction)
    limit_param: str
    sql_template: str

    def tables_read(self) -> List[str]:
        return sorted(set(self.tables.values()))

    def primary_table(self) -> str:
        return self.tables.get(self.predicate_alias, next(iter(self.tables.values())))


@dataclass
class DML:
    kind: str                       # UPDATE | INSERT | DELETE
    table: str
    rid: int = 0
    values: Dict[str, Any] = dc_field(default_factory=dict)
    rid_col: str = "rid"


# ---------------------------------------------------------------------------
# Tokenizer / parser (no regular expressions)
# ---------------------------------------------------------------------------

_PUNCT = set("(),.=;*<>+-")


def tokenize_sql(sql: str) -> List[str]:
    tokens: List[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch.isspace():
            i += 1
            continue
        if ch in _PUNCT:
            tokens.append(ch)
            i += 1
            continue
        if ch == ":":
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            tokens.append(sql[i:j])
            i = j
            continue
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            while j < n and sql[j] != quote:
                j += 1
            tokens.append(sql[i:j + 1])
            i = j + 1
            continue
        j = i
        while j < n and (sql[j].isalnum() or sql[j] in "_$"):
            j += 1
        tokens.append(sql[i:j])
        i = j
    return tokens


def _ident(token: str) -> str:
    return token.strip().strip('"').strip("'").lower()


def _split_top(tokens: Sequence[str], sep: str = ",") -> List[List[str]]:
    out: List[List[str]] = []
    cur: List[str] = []
    depth = 0
    for tok in tokens:
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
        if tok == sep and depth == 0:
            out.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        out.append(cur)
    return out


def parse_select(sql: str) -> QueryPlan:
    tokens = tokenize_sql(sql)
    upper = [t.upper() if (t.isalpha() or t.replace("_", "").isalpha()) else t
             for t in tokens]
    try:
        i_select = upper.index("SELECT")
        i_from = upper.index("FROM")
    except ValueError as exc:
        raise ValueError(f"not a SELECT statement: {sql[:120]}") from exc
    select_toks = tokens[i_select + 1:i_from]
    # Runtime query from items or agents table declared later.
    rest = tokens[i_from + 1:]
    rest_u = [t.upper() if t.isalpha() else t for t in rest]

    tables: Dict[str, str] = {}
    projections_raw: List[Tuple[str, str, str]] = []
    join_edges: List[Tuple[str, str, str, str]] = []

    def parse_projection(part: Sequence[str]) -> Tuple[str, str, str]:
        toks = [t for t in part if t]
        alias = ""
        if "AS" in [t.upper() for t in toks]:
            idx = [t.upper() for t in toks].index("AS")
            alias = _ident(toks[idx + 1])
            toks = toks[:idx]
        else:
            alias = _ident(toks[-1])
        if "." in toks:
            dot = toks.index(".")
            return _ident(toks[dot - 1]), _ident(toks[dot + 1]), alias
        return "", _ident(toks[-1]), alias

    for part in _split_top(select_toks, ","):
        projections_raw.append(parse_projection(part))

    # Identify clause boundaries in rest.
    clause_words = {"JOIN", "LEFT", "INNER", "WHERE", "ORDER", "BY", "LIMIT"}
    idx = 0
    n = len(rest)
    # FROM table alias
    if idx < n and rest_u[idx] == "FROM":
        idx += 1
    if idx + 1 >= n:
        raise ValueError("missing FROM table")
    first_table = _ident(rest[idx])
    first_alias = _ident(rest[idx + 1])
    tables[first_alias] = first_table
    idx += 2

    def find_clause(start: int, words: Sequence[str]) -> int:
        depth = 0
        for j in range(start, n):
            if rest[j] == "(":
                depth += 1
            elif rest[j] == ")":
                depth -= 1
            if depth == 0 and j > start and rest_u[j] in words:
                return j
        return n

    while idx < n:
        w = rest_u[idx] if idx < n else ""
        if w in ("LEFT", "INNER"):
            idx += 1
            continue
        if w == "JOIN":
            idx += 1
            jt = _ident(rest[idx])
            ja = _ident(rest[idx + 1])
            idx += 2
            tables[ja] = jt
            if idx < n and rest_u[idx] == "ON":
                idx += 1
                on_end = find_clause(idx, ("JOIN", "LEFT", "INNER", "WHERE",
                                           "ORDER", "LIMIT"))
                cond = rest[idx:on_end]
                # Parse t1.c1 = t2.c2 (possibly AND-joined).
                for piece in _split_and(cond):
                    if "=" in piece:
                        eq = piece.index("=")
                        left = piece[:eq]
                        right = piece[eq + 1:]
                        if "." in left and "." in right:
                            ld = left.index(".")
                            rd = right.index(".")
                            join_edges.append((
                                _ident(left[ld - 1]), _ident(left[ld + 1]),
                                _ident(right[rd - 1]), _ident(right[rd + 1])))
                idx = on_end
            continue
        break

    clause_words_map = {
        "WHERE": "WHERE", "ORDER": "ORDER", "LIMIT": "LIMIT",
    }
    predicate_alias = ""
    predicate_column = ""
    predicate_param = ""
    order_columns: List[Tuple[str, str, str]] = []
    limit_param = ""

    while idx < n:
        w = rest_u[idx]
        if w == "WHERE":
            idx += 1
            end = find_clause(idx, ("ORDER", "LIMIT"))
            cond = rest[idx:end]
            for piece in _split_and(cond):
                if "=" in piece:
                    eq = piece.index("=")
                    left = piece[:eq]
                    right = piece[eq + 1:]
                    if "." in left and right and right[0].startswith(":"):
                        ld = left.index(".")
                        predicate_alias = _ident(left[ld - 1])
                        predicate_column = _ident(left[ld + 1])
                        predicate_param = right[0][1:]
            idx = end
        elif w == "ORDER":
            idx += 1
            if idx < n and rest_u[idx] == "BY":
                idx += 1
            end = find_clause(idx, ("LIMIT",))
            for part in _split_top(rest[idx:end], ","):
                ptoks = list(part)
                direction = "ASC"
                if ptoks and ptoks[-1].upper() in ("ASC", "DESC"):
                    direction = ptoks[-1].upper()
                    ptoks = ptoks[:-1]
                if "." in ptoks:
                    dot = ptoks.index(".")
                    order_columns.append((_ident(ptoks[dot - 1]),
                                          _ident(ptoks[dot + 1]), direction))
            idx = end
        elif w == "LIMIT":
            idx += 1
            if idx < n:
                limit_param = rest[idx].lstrip(":")
                idx += 1
        else:
            idx += 1

    projections: List[Tuple[str, str, str]] = []
    projected_columns: Dict[str, List[str]] = {}
    for talias, col, alias in projections_raw:
        table = tables.get(talias, talias or next(iter(tables.values())))
        projections.append((table, col, alias))
        projected_columns.setdefault(table, [])
        if col not in projected_columns[table]:
            projected_columns[table].append(col)

    return QueryPlan(
        sql=sql, tables=tables, projections=projections,
        projected_columns=projected_columns, join_edges=join_edges,
        predicate_alias=predicate_alias, predicate_column=predicate_column,
        predicate_param=predicate_param, order_columns=order_columns,
        limit_param=limit_param, sql_template=sql)


def _split_and(tokens: Sequence[str]) -> List[List[str]]:
    out: List[List[str]] = []
    cur: List[str] = []
    for tok in tokens:
        if tok.upper() == "AND":
            out.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        out.append(cur)
    return out


def default_query_template() -> str:
    return (
        "SELECT i.rid AS rid, i.text AS text, i.text2 AS text2, "
        "i.score AS score, i.priority AS priority, i.status AS status, "
        "d.detail_text AS detail_text "
        "FROM items i JOIN details d ON d.rid = i.rid "
        "WHERE i.bucket = :bucket ORDER BY i.rid DESC LIMIT :limit")


def alt_query_template() -> str:
    """Distinct SQL query text over the same rows (cross-query V_map test)."""
    return (
        "SELECT i.rid AS rid, i.text AS text, i.text2 AS text2, "
        "i.score AS score, i.priority AS priority, i.status AS status, "
        "d.detail_text AS detail_text "
        "FROM items i JOIN details d ON d.rid = i.rid "
        "WHERE i.bucket = :bucket ORDER BY i.priority DESC, i.rid ASC "
        "LIMIT :limit")


def build_update_sql(table: str, rid: int, column: str,
                     value: Any) -> Tuple[str, Tuple[Any, ...]]:
    allowed_tables = {"items": "items", "details": "details"}
    if table not in allowed_tables:
        raise ValueError(f"unknown table {table}")
    allowed_cols = {
        "items": {"bucket", "text", "text2", "score", "priority", "status",
                  "updated_at", "view_count"},
        "details": {"detail_text"},
    }
    if column not in allowed_cols[table]:
        raise ValueError(f"unknown column {table}.{column}")
    return f"UPDATE {table} SET {column} = ? WHERE rid = ?", (value, rid)


def build_insert_item_sql(values: Dict[str, Any]) -> Tuple[str, Tuple[Any, ...]]:
    cols = ["rid", "bucket", "text", "text2", "score", "priority", "status",
            "updated_at", "view_count"]
    qs = ", ".join("?" for _ in cols)
    return (f"INSERT INTO items({', '.join(cols)}) VALUES ({qs})",
            tuple(values.get(c, "") for c in cols))


def build_insert_detail_sql(rid: int, detail_text: str) -> Tuple[str, Tuple[Any, ...]]:
    return ("INSERT INTO details(rid, detail_text) VALUES (?, ?)",
            (rid, detail_text))


def build_delete_sql(table: str, rid: int) -> Tuple[str, Tuple[Any, ...]]:
    if table not in ("items", "details"):
        raise ValueError(f"unknown table {table}")
    return f"DELETE FROM {table} WHERE rid = ?", (rid,)
