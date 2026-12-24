"""Per-method runners over traces, pair scenarios and delta/volatility episodes.

The runner handles only runtime inputs (rows, buckets, tasks, mutations and
SQL writes through RuntimeDB.apply_mutation); scoring and hidden gold stay in
the offline experiments/evaluator side.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .db import RuntimeDB
from .engine import LineageCacheEngine
from .models import MethodConfig, Mutation, TaskOutcome, TaskPlan


@dataclass
class MethodRunResult:
    method: str
    outcomes: List[TaskOutcome] = dc_field(default_factory=list)
    executed_mutations: int = 0
    cache_hits: int = 0
    timed_backend_requests: int = 0
    total_backend_requests: int = 0
    engine_entries: int = 0
    vmap_hits: int = 0
    dirty_rows: int = 0
    rows_total: int = 0
    state_eq_cutoffs: int = 0
    counters: Dict[str, int] = dc_field(default_factory=dict)
    wall_s: float = 0.0
    prewarm_wall_s: float = 0.0
    prewarm_calls: int = 0
    prewarm_prompt_tokens: int = 0
    prewarm_completion_tokens: int = 0
    prewarm_cohort_count: int = 0
    prewarm_entries: int = 0
    warmup_tasks_count: int = 0

    @property
    def total_ms(self) -> float:
        return float(sum(o.elapsed_ms for o in self.outcomes))


class MethodRunner:
    def __init__(self, initial_rows_by_db: Dict[str, Sequence[Any]],
                 bucket_maps: Dict[str, Dict[int, int]],
                 backend: Any, embedder: Any, config: MethodConfig,
                 tau_sem: float, salt: str, seed: int,
                 tfidf_model: Any = None, concurrency: int = 6) -> None:
        self.backend = backend
        self.embedder = embedder
        self.config = config
        self.tau_sem = float(tau_sem)
        self.salt = salt
        self.seed = int(seed)
        self.tfidf_model = tfidf_model
        self.concurrency = max(1, int(concurrency))
        self.dbs: Dict[str, RuntimeDB] = {}
        self.engines: Dict[str, LineageCacheEngine] = {}
        for key, rows in initial_rows_by_db.items():
            db = RuntimeDB(key, rows, bucket_maps.get(key, {}))
            eng = LineageCacheEngine(
                db, backend, embedder, config, tau_sem=tau_sem, salt=salt,
                seed=seed, tfidf_model=tfidf_model)
            self.dbs[key] = db
            self.engines[key] = eng

    def _run_tasks_parallel(self, tasks: Sequence[TaskPlan]) -> List[TaskOutcome]:
        if not tasks:
            return []
        if len(tasks) == 1 or self.concurrency <= 1:
            return [self.engines[t.db_key].handle_query(t) for t in tasks]

        def one(t: TaskPlan) -> TaskOutcome:
            return self.engines[t.db_key].handle_query(t)

        workers = min(self.concurrency, len(tasks))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(one, tasks))

    def run_warmup(self, warmup_tasks: Sequence[TaskPlan]) -> Dict[str, Any]:
        if not warmup_tasks:
            return {"wall_s": 0.0, "calls": 0, "prompt_tokens": 0,
                    "completion_tokens": 0, "cohort_count": 0,
                    "entries": 0, "n_tasks": 0}
        groups: Dict[str, List[TaskPlan]] = {}
        order: List[str] = []
        for t in warmup_tasks:
            if t.spec_id not in groups:
                groups[t.spec_id] = []
                order.append(t.spec_id)
            groups[t.spec_id].append(t)

        sim_wall = [0.0]
        sim_lock = threading.Lock()

        def run_group(spec_id: str) -> None:
            ms = 0.0
            for t in groups[spec_id]:
                out = self.engines[t.db_key].handle_query(t)
                ms = max(ms, float(out.elapsed_ms))
            with sim_lock:
                sim_wall[0] += ms

        req0 = int(getattr(self.backend, "requests", 0))
        pt0 = int(getattr(self.backend, "prompt_tokens", 0))
        ct0 = int(getattr(self.backend, "completion_tokens", 0))
        t0 = time.perf_counter()
        if len(order) <= 1 or self.concurrency <= 1:
            for sid in order:
                run_group(sid)
        else:
            setup_c = max(self.concurrency, 16)
            with ThreadPoolExecutor(max_workers=min(setup_c, len(order))) as ex:
                list(ex.map(run_group, order))
        wall = time.perf_counter() - t0
        if not getattr(self.backend, "is_real", True) and warmup_tasks:
            wall = max(1e-6, sim_wall[0] / 1000.0)
        req1 = int(getattr(self.backend, "requests", 0))
        pt1 = int(getattr(self.backend, "prompt_tokens", 0))
        ct1 = int(getattr(self.backend, "completion_tokens", 0))
        cohorts = {(t.db_key, int(t.partition)) for t in warmup_tasks}
        return {
            "wall_s": float(wall),
            "calls": int(req1 - req0),
            "prompt_tokens": int(pt1 - pt0),
            "completion_tokens": int(ct1 - ct0),
            "cohort_count": int(len(cohorts)),
            "entries": int(sum(len(e._entries) for e in self.engines.values())),
            "n_tasks": int(len(warmup_tasks)),
        }

    def run_trace(self, trace: Any) -> MethodRunResult:
        warm = {"wall_s": 0.0, "calls": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "cohort_count": 0,
                "entries": 0, "n_tasks": 0}
        # Round-5 symmetric warmup: EVERY method (including uncached and
        # monolithic baselines) executes the exact same warmup task list when
        # the trace defines one (A2 warm-steady); warmup timings/tokens are
        # excluded from timed outcomes and wall_s is measured after warmup.
        if getattr(trace, "warmup_tasks", None):
            warm = self.run_warmup(getattr(trace, "warmup_tasks", []))
        req_before = int(getattr(self.backend, "requests", 0))
        t0 = time.perf_counter()
        outcomes: List[TaskOutcome] = []
        sim_wall_ms = 0.0
        for wave in trace.waves:
            for mut in wave.mutations:
                db = self.dbs.get(mut.db_key)
                if db is not None:
                    db.apply_mutation(mut)
            outs = self._run_tasks_parallel(wave.tasks)
            outcomes.extend(outs)
            if outs and not getattr(self.backend, "is_real", True):
                sim_wall_ms += max(float(o.elapsed_ms) for o in outs)
        wall_s = time.perf_counter() - t0
        if not getattr(self.backend, "is_real", True):
            wall_s = max(float(sim_wall_ms) / 1000.0, 1e-6)
        req_after = int(getattr(self.backend, "requests", 0))
        res = MethodRunResult(method=self.config.name, outcomes=outcomes)
        res.executed_mutations = int(sum(d.executed_mutations
                                         for d in self.dbs.values()))
        res.cache_hits = sum(int(o.clean_hit) for o in outcomes)
        res.timed_backend_requests = req_after - req_before
        res.total_backend_requests = req_after
        res.engine_entries = sum(len(e._entries) for e in self.engines.values())
        res.vmap_hits = sum(int(getattr(o, "vmap_hits", 0)) for o in outcomes)
        res.dirty_rows = sum(int(getattr(o, "dirty_rows", 0)) for o in outcomes)
        res.rows_total = sum(int(getattr(o, "rows_total", 0)) for o in outcomes)
        res.state_eq_cutoffs = sum(int(getattr(o, "state_eq_cutoff", 0)) for o in outcomes)
        res.wall_s = float(wall_s)
        res.prewarm_wall_s = float(warm["wall_s"])
        res.prewarm_calls = int(warm["calls"])
        res.prewarm_prompt_tokens = int(warm["prompt_tokens"])
        res.prewarm_completion_tokens = int(warm["completion_tokens"])
        res.prewarm_cohort_count = int(warm["cohort_count"])
        res.prewarm_entries = int(warm["entries"])
        res.warmup_tasks_count = int(warm["n_tasks"])
        counters: Dict[str, int] = {}
        for eng in self.engines.values():
            for k, v in eng.stats.items():
                counters[k] = counters.get(k, 0) + int(v)
        res.counters = counters
        return res

    def close(self) -> None:
        for db in self.dbs.values():
            db.close()


# ---------------------------------------------------------------------------
# Scenario-level runners (tiny dedicated runtime DB per scenario)
# ---------------------------------------------------------------------------

def _build_engine(rows: Sequence[Any], bucket_map: Dict[int, int],
                  db_key: str, backend: Any, embedder: Any,
                  config: MethodConfig, tau_sem: float, salt: str,
                  seed: int, tfidf_model: Any = None
                  ) -> Tuple[RuntimeDB, LineageCacheEngine]:
    db = RuntimeDB(db_key, rows, bucket_map)
    eng = LineageCacheEngine(
        db, backend, embedder, config, tau_sem=tau_sem, salt=salt,
        seed=seed, tfidf_model=tfidf_model)
    return db, eng


def run_pair_scenarios(scenarios: Sequence[Any], backend: Any, embedder: Any,
                       config: MethodConfig, tau_sem: float, salt: str,
                       seed: int, concurrency: int = 6
                       ) -> Dict[str, Dict[str, Any]]:
    """Run prime -> mutation -> timed post query in barrier-free pull pools."""
    out: Dict[str, Dict[str, Any]] = {}
    c = max(1, int(concurrency))
    setup_c = max(c, 16) if c > 1 else 1
    if not scenarios:
        return out

    def _run_pool(fn, items: Sequence[Any], workers: int = c) -> List[Any]:
        if not items:
            return []
        if len(items) == 1 or workers <= 1:
            return [fn(it) for it in items]
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as ex:
            return list(ex.map(fn, items))

    # Group by stratum so each stratum's timed posts execute together in a
    # single pull-based pool without chunk barriers or cross-stratum mixing.
    by_stratum: Dict[str, List[Any]] = {}
    stratum_order: List[str] = []
    for sc in scenarios:
        st = str(getattr(sc, "stratum", ""))
        if st not in by_stratum:
            by_stratum[st] = []
            stratum_order.append(st)
        by_stratum[st].append(sc)

    for st in stratum_order:
        group = by_stratum[st]
        states = []
        for sc in group:
            db, eng = _build_engine(
                sc.base_rows, sc.bucket_map, sc.db_key, backend, embedder,
                config, tau_sem, salt, seed)
            states.append((sc, db, eng))

        if config.kind not in ("uncached", "uncached_prefixbatch"):
            primes = _run_pool(lambda it: it[2].handle_query(it[0].prime_task),
                               states, workers=setup_c)
        else:
            primes = [None for _ in states]
        for sc, db, eng in states:
            for mut in sc.mutations:
                db.apply_mutation(mut)
        t_post0 = time.perf_counter()
        posts = _run_pool(lambda it: it[2].handle_query(it[0].post_task),
                          states, workers=c)
        post_wall = time.perf_counter() - t_post0
        if not getattr(backend, "is_real", True) and posts:
            post_wall = max(1e-6, float(sum(o.elapsed_ms for o in posts))
                            / 1000.0 / max(1, min(c, len(posts))))
        for (sc, db, eng), pre, post in zip(states, primes, posts):
            out[sc.scenario_id] = {"pre": pre, "post": post,
                                   "db": db, "engine": eng,
                                   "post_wall_s": float(post_wall),
                                   "stratum_wall_s": float(post_wall)}
            db.close()
    return out


def run_delta_episodes(episodes: Sequence[Any], backend: Any, embedder: Any,
                       config: MethodConfig, tau_sem: float, salt: str,
                       seed: int, concurrency: int = 6
                       ) -> Dict[str, Dict[str, Any]]:
    """Run prime -> (stage1 -> advance -> stage2 | stage1) -> timed post.

    All non-uncached methods (including ablation_no_delta_patch and k=6) run
    their genuine prime pass so vLLM APC prefix caches are identically warmed
    before timed post queries.  Pull-based pools per k eliminate chunk barriers
    and cross-k batch interference.
    """
    out: Dict[str, Dict[str, Any]] = {}
    c = max(1, int(concurrency))
    setup_c = max(c, 16) if c > 1 else 1
    if not episodes:
        return out

    def _run_pool(fn, items: Sequence[Any], workers: int = c) -> List[Any]:
        if not items:
            return []
        if len(items) == 1 or workers <= 1:
            return [fn(it) for it in items]
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as ex:
            return list(ex.map(fn, items))

    by_k: Dict[int, List[Any]] = {}
    k_order: List[int] = []
    for ep in episodes:
        kv = int(getattr(ep, "k", 0))
        if kv not in by_k:
            by_k[kv] = []
            k_order.append(kv)
        by_k[kv].append(ep)

    for kv in k_order:
        group = by_k[kv]
        states = []
        for ep in group:
            db, eng = _build_engine(
                ep.base_rows, ep.bucket_map, ep.db_key, backend, embedder,
                config, tau_sem, salt, seed)
            states.append((ep, db, eng))

        # Phase 1 (untimed): prime all non-uncached engines in one pull pool.
        if config.kind not in ("uncached", "uncached_prefixbatch"):
            _run_pool(lambda it: it[2].handle_query(it[0].prime_task),
                      states, workers=setup_c)

        # Phase 2 (untimed): advance depth-2 episodes so delta-patching tests
        # genuine sequential patch chains (depth 0 -> 1 -> 2).
        depth2 = [st for st in states if st[0].advance_task is not None]
        depth1 = [st for st in states if st[0].advance_task is None]
        advance_out: Dict[str, TaskOutcome] = {}
        if depth2:
            for ep, db, eng in depth2:
                for mut in ep.stage1_mutations:
                    db.apply_mutation(mut)
            if (config.kind not in ("uncached", "uncached_prefixbatch") and
                    bool(getattr(config, "use_delta_patch", True)) and
                    kv <= int(config.k_max)):
                adv_outs = _run_pool(
                    lambda it: it[2].handle_query(it[0].advance_task),
                    depth2, workers=setup_c)
                for (ep, _db, _eng), o in zip(depth2, adv_outs):
                    advance_out[ep.episode_id] = o
            for ep, db, eng in depth2:
                for mut in ep.stage2_mutations:
                    db.apply_mutation(mut)
        for ep, db, eng in depth1:
            for mut in ep.stage1_mutations:
                db.apply_mutation(mut)

        # Phase 3 (timed): run all post queries for this k in one pull pool.
        t_post0 = time.perf_counter()
        post_outs = _run_pool(
            lambda it: it[2].handle_query(it[0].post_task), states, workers=c)
        post_wall = time.perf_counter() - t_post0
        if not getattr(backend, "is_real", True) and post_outs:
            post_wall = max(1e-6, float(sum(o.elapsed_ms for o in post_outs))
                            / 1000.0 / max(1, min(c, len(post_outs))))
        for (ep, db, eng), post in zip(states, post_outs):
            rec = {"post": post, "advance": advance_out.get(ep.episode_id),
                   "db": db, "engine": eng, "post_wall_s": float(post_wall),
                   "k_wall_s": float(post_wall)}
            out[ep.episode_id] = rec
            db.close()
    return out


def run_volatility_cohorts(cohorts: Sequence[Any], backend: Any,
                           embedder: Any, config: MethodConfig,
                           tau_sem: float, salt: str, seed: int,
                           concurrency: int = 6
                           ) -> Dict[str, List[TaskOutcome]]:
    """Run 3-wave full-miss cohorts concurrently (waves sequential per cohort)."""
    c = max(1, int(concurrency))

    def run_cohort(cohort: Any) -> Tuple[str, List[TaskOutcome]]:
        db, eng = _build_engine(
            cohort.base_rows, cohort.bucket_map, cohort.db_key, backend,
            embedder, config, tau_sem, salt, seed)
        outs: List[TaskOutcome] = []
        for wi, task in enumerate(cohort.wave_tasks):
            for mut in cohort.wave_mutations[wi]:
                db.apply_mutation(mut)
            outs.append(eng.handle_query(task))
        db.close()
        return cohort.cohort_id, outs

    if len(cohorts) <= 1 or c == 1:
        results = [run_cohort(ch) for ch in cohorts]
    else:
        with ThreadPoolExecutor(max_workers=min(c, len(cohorts))) as ex:
            results = list(ex.map(run_cohort, cohorts))
    return {cid: outs for cid, outs in results}


def run_uncached_for_pair(sc: Any, backend: Any, embedder: Any,
                          config: MethodConfig, tau_sem: float, salt: str,
                          seed: int) -> TaskOutcome:
    db, eng = _build_engine(
        sc.base_rows, sc.bucket_map, sc.db_key, backend, embedder, config,
        tau_sem, salt, seed)
    for mut in sc.mutations:
        db.apply_mutation(mut)
    o = eng.handle_query(sc.post_task)
    db.close()
    return o
