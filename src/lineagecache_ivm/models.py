"""Core data models for LineageCache-IVM (Round 1).

Runtime modules (engine, prompts, sqlast, db, backend, runner) receive only
runtime rows, queries, specs and mutations.  Hidden semantic labels live in
the catalog / offline evaluator / workload trace and are never stored in the
runtime SQLite tables or sent to the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Backend I/O
# ---------------------------------------------------------------------------

@dataclass
class ProbeRequest:
    prompt: str
    system: str = ""
    kind: str = "full"          # full | patch | eval | probe | specmvcc
    max_tokens: int = 256
    temperature: float = 0.0
    salt: str = ""
    meta: Dict[str, Any] = dc_field(default_factory=dict)


@dataclass
class ProbeResult:
    text: str = ""
    answer: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0
    error: str = ""
    raw_answer: str = ""
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    streamed: bool = False

    @property
    def ok(self) -> bool:
        return not self.error


# ---------------------------------------------------------------------------
# Real-database rows and specs
# ---------------------------------------------------------------------------

@dataclass
class RowRecord:
    db_key: str
    rid: int
    text: str
    text2: str = ""
    detail_text: str = ""
    label: str = ""
    hidden: Dict[str, Any] = dc_field(default_factory=dict)
    meta: Dict[str, Any] = dc_field(default_factory=dict)
    source_pk: str = ""
    real: bool = True
    semantic_class: str = ""


@dataclass
class DbSpec:
    key: str
    real: bool
    path: str
    real_tables: List[str]
    real_joins: List[str]
    text_sources: List[str]
    hidden_col: str
    hidden_kind: str
    label_question: str
    unit_name: str
    predicate_phrase: str
    allowed_labels: Tuple[str, ...]
    positive_label: str
    records: List[RowRecord] = dc_field(default_factory=list)
    dev_rows: List[RowRecord] = dc_field(default_factory=list)
    active_rows: List[RowRecord] = dc_field(default_factory=list)
    donor_rows: List[RowRecord] = dc_field(default_factory=list)
    stats: Dict[str, Any] = dc_field(default_factory=dict)
    schema_report: Dict[str, Any] = dc_field(default_factory=dict)
    rank_score: float = 0.0
    selection_note: str = ""

    def text_stats(self) -> Dict[str, Any]:
        joined = []
        for r in self.records:
            joined.append(" ".join(x for x in (r.text, r.text2, r.detail_text) if x))
        lengths = sorted(estimate_tokens(t) for t in joined)
        if not lengths:
            return {"rows": 0, "distinct_joined_text": 0,
                    "mean_tokens": 0.0, "p50_tokens": 0, "p95_tokens": 0,
                    "min_tokens": 0, "max_tokens": 0}
        p50 = lengths[min(len(lengths) - 1, int(0.50 * len(lengths)))]
        p95 = lengths[min(len(lengths) - 1, int(0.95 * len(lengths)))]
        return {
            "rows": len(self.records),
            "distinct_joined_text": len(set(joined)),
            "mean_tokens": round(sum(lengths) / len(lengths), 2),
            "p50_tokens": int(p50),
            "p95_tokens": int(p95),
            "min_tokens": int(lengths[0]),
            "max_tokens": int(lengths[-1]),
        }


@dataclass
class QuerySpec:
    """A parameterized SQL cohort query plus natural-language paraphrases."""

    spec_id: str
    db_key: str
    sql_template: str
    partition: int
    limit: int
    cohort_name: str
    paraphrases: List[str]
    label_question: str
    unit_name: str
    allowed_labels: Tuple[str, ...]
    positive_label: str
    flag_rule: str
    phase: str = "timed"        # timed | warmup | dev | pair | delta | volatility
    tags: Dict[str, Any] = dc_field(default_factory=dict)


@dataclass
class TaskPlan:
    task_id: str
    spec_id: str
    db_key: str
    query_text: str
    sql_template: str
    partition: int
    limit: int
    label_question: str
    unit_name: str
    allowed_labels: Tuple[str, ...]
    positive_label: str
    flag_rule: str
    phase: str = "timed"
    part: str = "partA"
    tags: Dict[str, Any] = dc_field(default_factory=dict)


@dataclass
class Mutation:
    kind: str                   # metadata | benign_text | operational | text | insert | delete
    db_key: str
    table: str
    rid: int                    # target rowid (for insert: assigned new rid)
    column: str = ""
    value: Any = None
    bucket: int = 0
    fields: Dict[str, Any] = dc_field(default_factory=dict)
    old_label: str = ""
    new_label: str = ""
    note: str = ""
    extra: Dict[str, Any] = dc_field(default_factory=dict)


@dataclass
class TaskOutcome:
    task_id: str
    spec_id: str
    db_key: str
    phase: str
    part: str
    elapsed_ms: float
    calls_full: int = 0
    calls_patch: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    clean_hit: int = 0
    delta_patch: int = 0
    full_recompute: int = 0
    patch_fallback: int = 0
    stale_hit_invariant: int = 0
    vmap_hits: int = 0
    rows_total: int = 0
    dirty_rows: int = 0
    state_eq_cutoff: int = 0
    output: Dict[str, Any] = dc_field(default_factory=dict)
    retrieved_rows_digest: str = ""
    query_text_digest: str = ""
    retrieved_rset_digest: str = ""
    tags: Dict[str, Any] = dc_field(default_factory=dict)


@dataclass
class MethodConfig:
    name: str
    kind: str = "lineage"      # lineage | uncached | monolithic | table_flush | stateless | vcache | tfidf
    use_lineage: bool = True
    use_col_projection: bool = True
    use_delta_patch: bool = True
    use_volatility_order: bool = True
    use_phantom_guard: bool = True
    use_vmap: bool = True
    use_state_eq_cutoff: bool = True
    semantic_lookup: bool = False
    exact_sql_key: bool = False
    vcache: bool = False
    audit_rate: float = 0.0
    isolated: bool = False
    k_max: int = 3
    d_max: int = 2
    in_prompt_epoch_tags: bool = False
    fixed_slot_padding: bool = False
    use_dmax_cap: bool = True
    dirty_frac_cap: float = 0.25
    # Round 4: Adaptive Shared-Prefix Micro-View Execution (PrefixBatch-IVM)
    use_prefixbatch: bool = False
    prefix_batch_size: int = 8
    ordering_mode: str = ""      # "" -> volatility if use_volatility_order else canonical
    # Round 6: APC toggle (unique monotonic cache_salt per request) and
    # insertion-safe per-query row-cache baselines.
    disable_apc_salt: bool = False
    fair_row_cache: bool = False
    unsafe_post_lineage: bool = False

    def cache_epoch_key(self) -> str:
        return "col" if self.use_col_projection else "full"


# ---------------------------------------------------------------------------
# Pre-registered method configurations (same names used in raw JSONL)
# ---------------------------------------------------------------------------

# Round 3/legacy full-row monolithic prompt config (kept for tests and as
# the monolithic M=34 ablation in Round 4).
FULL = MethodConfig(name="lineagecache_ivm_full", use_dmax_cap=False)
M34_ABLATION = MethodConfig(name="lineagecache_ivm_m34_ablation",
                            use_dmax_cap=False)
DEFAULT_PREFIX_BATCH_B = 4
PREFIXBATCH = MethodConfig(
    name="lineagecache_ivm_prefixbatch", use_dmax_cap=False,
    use_prefixbatch=True, prefix_batch_size=DEFAULT_PREFIX_BATCH_B)
PB_B1 = MethodConfig(
    name="prefixbatch_b1", use_dmax_cap=False, use_prefixbatch=True,
    prefix_batch_size=1)
PB_B4 = MethodConfig(
    name="prefixbatch_b4", use_dmax_cap=False, use_prefixbatch=True,
    prefix_batch_size=4)
PB_B8 = MethodConfig(
    name="prefixbatch_b8", use_dmax_cap=False, use_prefixbatch=True,
    prefix_batch_size=8)

UNCACHED_LOTUS = MethodConfig(
    name="uncached_lotus_apc", kind="uncached", use_lineage=False,
    use_col_projection=False, use_delta_patch=False,
    use_volatility_order=False, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, isolated=True)
UNCACHED_PREFIXBATCH = MethodConfig(
    name="uncached_lotus_prefixbatch", kind="uncached_prefixbatch",
    use_lineage=False, use_col_projection=False, use_delta_patch=False,
    use_volatility_order=True, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, isolated=True, use_prefixbatch=True,
    prefix_batch_size=DEFAULT_PREFIX_BATCH_B)

FRESH_VOL_ORACLE = MethodConfig(
    name="fresh_7b_oracle_volatility", kind="uncached", use_lineage=False,
    use_col_projection=False, use_delta_patch=False,
    use_volatility_order=True, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, isolated=True)

MONOLITHIC_APC = MethodConfig(
    name="monolithic_vllm_apc", kind="monolithic", use_lineage=False,
    use_col_projection=False, use_delta_patch=False,
    use_volatility_order=False, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, isolated=True)

# Exact normalized SQL AST + sorted bound-parameter key ONLY (zero embedding).
TABLE_FLUSH = MethodConfig(
    name="table_flush_cache", kind="table_flush", use_lineage=False,
    use_col_projection=False, use_delta_patch=False,
    use_volatility_order=False, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, semantic_lookup=False, exact_sql_key=True)

STATELESS = MethodConfig(
    name="stateless_sql_plan_cache", kind="stateless", use_lineage=False,
    use_col_projection=False, use_delta_patch=False,
    use_volatility_order=False, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, semantic_lookup=False, exact_sql_key=True)

# ONLY vcache_adaptive_semantic uses approximate embedding lookup (tau_sem).
VCACHE = MethodConfig(
    name="stateless_vcache", kind="vcache", use_lineage=False,
    use_col_projection=False, use_delta_patch=False,
    use_volatility_order=False, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, semantic_lookup=True, vcache=True,
    audit_rate=0.05)

VCACHE_ADAPTIVE_SEMANTIC = VCACHE
QUERY_MVCC = MethodConfig(
    name="query_level_col_mvcc", use_lineage=True,
    use_col_projection=True, use_delta_patch=False,
    use_volatility_order=True, use_phantom_guard=True, use_vmap=False,
    use_state_eq_cutoff=False)
QUERY_MVCC_BSTAR = MethodConfig(
    name="query_level_col_mvcc_bstar", use_lineage=True,
    use_col_projection=True, use_delta_patch=False,
    use_volatility_order=True, use_phantom_guard=True, use_vmap=False,
    use_state_eq_cutoff=False, use_prefixbatch=True,
    prefix_batch_size=DEFAULT_PREFIX_BATCH_B)
NO_VMAP_SHARING = MethodConfig(
    name="ablation_no_vmap_sharing", use_lineage=True,
    use_col_projection=True, use_delta_patch=False,
    use_volatility_order=True, use_phantom_guard=True, use_vmap=False,
    use_state_eq_cutoff=False, use_prefixbatch=True,
    prefix_batch_size=DEFAULT_PREFIX_BATCH_B)

SEMMV_UNARY = MethodConfig(
    name="semmv_unary_mvcc", use_lineage=True,
    use_col_projection=True, use_delta_patch=True,
    use_volatility_order=False, use_phantom_guard=False, use_vmap=True,
    use_state_eq_cutoff=False, use_dmax_cap=False,
    ordering_mode="canonical")

NO_DELTA_PATCH = MethodConfig(
    name="ablation_no_delta_patch", use_delta_patch=False, use_dmax_cap=False)

NO_COL_PROJECTION = MethodConfig(
    name="ablation_no_col_projection", use_col_projection=False)

NO_VOLATILITY_ORDER = MethodConfig(
    name="ablation_naive_prefix_order", use_volatility_order=False,
    ordering_mode="updated_desc")
CANONICAL_UNORDERED = NO_VOLATILITY_ORDER

NO_PHANTOM_GUARD = MethodConfig(
    name="ablation_no_phantom_guard", use_phantom_guard=False, use_dmax_cap=False)

NO_STATE_EQUIV_CUTOFF = MethodConfig(
    name="ablation_no_state_equiv_cutoff", use_state_eq_cutoff=False, use_dmax_cap=False)
NO_STATE_EQ_CUTOFF = NO_STATE_EQUIV_CUTOFF

FORCED_DMAX2_REBUILD = MethodConfig(
    name="ablation_forced_dmax2_rebuild", use_dmax_cap=True, d_max=2,
    dirty_frac_cap=0.25)

NO_VMAP_NO_DELTA = MethodConfig(
    name="ablation_no_vmap_no_delta", use_vmap=False, use_delta_patch=False,
    use_state_eq_cutoff=False)

IN_PROMPT_EPOCH_TAG = MethodConfig(
    name="ablation_inprompt_epoch_tag", in_prompt_epoch_tags=True)
IN_PROMPT_EPOCH_TAGS = IN_PROMPT_EPOCH_TAG

SLOT_PADDING_48TOK = MethodConfig(
    name="ablation_fixed_48tok_padding", fixed_slot_padding=True)
FIXED_SLOT_PADDING = SLOT_PADDING_48TOK

TFIDF = MethodConfig(
    name="tfidf_logreg_bm25_cpu", kind="tfidf", use_lineage=False,
    use_col_projection=False, use_delta_patch=False,
    use_volatility_order=False, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, isolated=True)

REGEX_RUBRIC = MethodConfig(
    name="adversarial_rubric_regex", kind="regex", use_lineage=False,
    use_col_projection=False, use_delta_patch=False,
    use_volatility_order=False, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, isolated=True)

E1_PART_A1_METHODS = [
    FULL, UNCACHED_LOTUS, MONOLITHIC_APC, STATELESS, VCACHE,
    TABLE_FLUSH, QUERY_MVCC, SEMMV_UNARY, NO_DELTA_PATCH,
]
E1_PART_A_METHODS = E1_PART_A1_METHODS
E1_PART_A_GPU_METHODS = list(E1_PART_A1_METHODS)
E1_PART_A2_METHODS = [
    FULL, STATELESS, TABLE_FLUSH, VCACHE, QUERY_MVCC, SEMMV_UNARY,
]
E1_PART_B_METHODS = [
    FULL, UNCACHED_LOTUS, QUERY_MVCC, SEMMV_UNARY, NO_PHANTOM_GUARD,
    NO_STATE_EQUIV_CUTOFF, NO_DELTA_PATCH, STATELESS, TABLE_FLUSH, VCACHE,
]
E2_DELTA_METHODS = [FULL, QUERY_MVCC, NO_DELTA_PATCH, UNCACHED_LOTUS]
E2_VOL_METHODS = [FULL, UNCACHED_LOTUS, FRESH_VOL_ORACLE,
                  CANONICAL_UNORDERED, IN_PROMPT_EPOCH_TAG,
                  SLOT_PADDING_48TOK]
E2_PART_A1_METHODS = [
    FULL, FORCED_DMAX2_REBUILD, QUERY_MVCC, NO_DELTA_PATCH, STATELESS,
    TABLE_FLUSH, UNCACHED_LOTUS,
]
E2_PART_A2_METHODS = [FULL, QUERY_MVCC, NO_DELTA_PATCH, UNCACHED_LOTUS]
E2_PART_A_METHODS = E2_PART_A1_METHODS
E3_SLICE_A_METHODS = [FULL, UNCACHED_LOTUS, QUERY_MVCC, SEMMV_UNARY,
                      STATELESS, TABLE_FLUSH]
E3_SLICE_C_METHODS = [FULL, UNCACHED_LOTUS, NO_PHANTOM_GUARD,
                      NO_STATE_EQUIV_CUTOFF, SEMMV_UNARY, STATELESS,
                      TABLE_FLUSH]

# Round 4 method suites -----------------------------------------------------
E1_R4_PARETO_METHODS = [PB_B1, PB_B4, PB_B8, M34_ABLATION, UNCACHED_LOTUS]
E1_R4_BASELINE_METHODS = [
    PREFIXBATCH, UNCACHED_LOTUS, UNCACHED_PREFIXBATCH, MONOLITHIC_APC,
    TABLE_FLUSH, STATELESS, VCACHE, QUERY_MVCC, QUERY_MVCC_BSTAR,
    SEMMV_UNARY, M34_ABLATION,
]
E1_R4_PART_B_METHODS = [
    PREFIXBATCH, M34_ABLATION, UNCACHED_LOTUS, QUERY_MVCC, SEMMV_UNARY,
    NO_PHANTOM_GUARD, NO_STATE_EQUIV_CUTOFF, STATELESS, TABLE_FLUSH, VCACHE,
]
E2_R4_A1_METHODS = [
    PREFIXBATCH, QUERY_MVCC, NO_VMAP_SHARING, NO_STATE_EQUIV_CUTOFF,
    FORCED_DMAX2_REBUILD, UNCACHED_LOTUS,
]
E2_R4_A2_METHODS = [PREFIXBATCH, M34_ABLATION, QUERY_MVCC,
                    UNCACHED_PREFIXBATCH]
E2_R4_B1_METHODS = [PREFIXBATCH, QUERY_MVCC, QUERY_MVCC_BSTAR]
E2_R4_B2_METHODS = [M34_ABLATION, FRESH_VOL_ORACLE, NO_VOLATILITY_ORDER,
                    IN_PROMPT_EPOCH_TAG, SLOT_PADDING_48TOK, UNCACHED_LOTUS]
E3_R4_A_METHODS = [PREFIXBATCH, UNCACHED_LOTUS, UNCACHED_PREFIXBATCH,
                   TABLE_FLUSH, QUERY_MVCC, SEMMV_UNARY]

# Round 6 method suites -----------------------------------------------------
R6_ABLATION_NO_PHANTOM_GUARD = MethodConfig(
    name="ablation_no_phantom_guard", use_lineage=True,
    use_col_projection=True, use_delta_patch=True,
    use_volatility_order=False, use_phantom_guard=False, use_vmap=True,
    use_state_eq_cutoff=False, use_dmax_cap=False,
    ordering_mode="canonical")

FAIR_ROW_CACHE_MONOLITHIC = MethodConfig(
    name="fair_row_cache_monolithic", kind="fair_row_cache",
    use_lineage=True, use_col_projection=True, use_delta_patch=False,
    use_volatility_order=False, use_phantom_guard=True, use_vmap=False,
    use_state_eq_cutoff=False, use_prefixbatch=False, use_dmax_cap=False,
    ordering_mode="canonical", fair_row_cache=True)

FAIR_ROW_CACHE_B4_FULLROW = MethodConfig(
    name="fair_row_cache_b4_fullrow", kind="fair_row_cache",
    use_lineage=True, use_col_projection=False, use_delta_patch=False,
    use_volatility_order=True, use_phantom_guard=True, use_vmap=False,
    use_state_eq_cutoff=False, use_prefixbatch=True, prefix_batch_size=4,
    use_dmax_cap=False, ordering_mode="volatility", fair_row_cache=True)

FAIR_ROW_CACHE_B4_COL = MethodConfig(
    name="fair_row_cache_b4_col", kind="fair_row_cache",
    use_lineage=True, use_col_projection=True, use_delta_patch=False,
    use_volatility_order=True, use_phantom_guard=True, use_vmap=False,
    use_state_eq_cutoff=False, use_prefixbatch=True, prefix_batch_size=4,
    use_dmax_cap=False, ordering_mode="volatility", fair_row_cache=True)

E1_R6_CONCURRENT_METHODS = [
    PREFIXBATCH, PB_B1, QUERY_MVCC_BSTAR, FAIR_ROW_CACHE_B4_FULLROW,
    UNCACHED_PREFIXBATCH, R6_ABLATION_NO_PHANTOM_GUARD,
]
ABLATION_UNSAFE_POST_LINEAGE_CPU = MethodConfig(
    name="ablation_unsafe_post_lineage_cpu", use_dmax_cap=False,
    use_prefixbatch=True, prefix_batch_size=4, unsafe_post_lineage=True)
R6_LCIVM_B1 = MethodConfig(
    name="lineagecache_ivm_b1", use_dmax_cap=False, use_prefixbatch=True,
    prefix_batch_size=1)
E2_R6_MAIN_METHODS = [
    PREFIXBATCH, PB_B1, QUERY_MVCC_BSTAR, UNCACHED_PREFIXBATCH,
    UNCACHED_LOTUS, FAIR_ROW_CACHE_MONOLITHIC, FAIR_ROW_CACHE_B4_FULLROW,
    FAIR_ROW_CACHE_B4_COL, TABLE_FLUSH, STATELESS,
]
E2_R6_WRITE_SWEEP_METHODS = [
    PREFIXBATCH, QUERY_MVCC_BSTAR, FAIR_ROW_CACHE_B4_FULLROW,
    UNCACHED_PREFIXBATCH,
]
E2_R6_BOUNDARY_METHODS = [
    PREFIXBATCH, QUERY_MVCC_BSTAR, FAIR_ROW_CACHE_B4_COL,
    UNCACHED_PREFIXBATCH, UNCACHED_LOTUS,
]


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int((len(str(text)) + 3) // 4))
