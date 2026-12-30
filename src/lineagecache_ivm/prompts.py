"""Prompt builders and model-output parsing for LineageCache-IVM.

Only runtime rows (real text fields and live operational columns) are placed
in prompts.  Hidden semantic labels and unprojected metadata columns never
enter a prompt.  There is no regex or text-content heuristic in this module.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import RowRecord, TaskPlan, estimate_tokens

SYSTEM_PROMPT = (
    "You are a precise data analyst. Reply with ONLY one minified "
    "single-line JSON object: no markdown fences, no spaces or newlines."
)

PROMPT_VERSION = "lcivm-json-v1"


def _clean_field(v: Any) -> str:
    s = str(v if v is not None else "")
    s = s.replace("\n", " ").replace("\r", " ").replace("||", "|")
    return s.strip()


def serialize_row_line(row: Dict[str, Any], epoch_tag: str = "",
                       slot_padding: bool = False,
                       prefix: str = "ROW") -> str:
    try:
        prio_val = int(float(row.get("priority", 1)))
    except Exception:
        prio_val = 1
    band = "HIGH" if prio_val >= 3 else "LOW"
    ctx = _clean_field(row.get("text2", ""))
    det = _clean_field(row.get("detail_text", ""))
    info = (ctx + "; " + det).strip("; ") if (ctx or det) else ""
    line = (
        f"{prefix} {row['rid']} || text={_clean_field(row.get('text', ''))} "
        f"|| info={info} "
        f"|| priority_band={band} "
        f"|| status={_clean_field(row.get('status', 'active'))}"
    )
    if epoch_tag:
        line += f" || epoch={_clean_field(epoch_tag)}"
    if slot_padding:
        line += " || slot=" + (" reserved" * 48)
    return line


def _label_list(allowed_labels: Sequence[str]) -> str:
    return ", ".join(str(x) for x in allowed_labels)


def themes_from_allowed(allowed_labels: Sequence[str]) -> List[str]:
    labs = [str(x) for x in allowed_labels]
    if labs and all(l.endswith("_high") or l.endswith("_low") for l in labs):
        out: List[str] = []
        for l in labs:
            th = l.rsplit("_", 1)[0]
            if th not in out:
                out.append(th)
        return out
    return []


def resolve_theme_label(raw: Any, allowed_labels: Sequence[str],
                        priority: Any) -> str:
    """Resolve a model theme (or full label) to a canonical 4-class label."""
    norm = normalize_label(raw, allowed_labels)
    if norm:
        return norm
    themes = themes_from_allowed(allowed_labels)
    if not themes:
        return ""
    s = str(raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    matched = None
    for th in themes:
        tl = str(th).lower()
        if s == tl or s == tl.replace("_", ""):
            matched = th
            break
    if matched is None:
        return ""
    try:
        prio = int(float(priority))
    except Exception:
        prio = 1
    cand = f"{matched}_{'high' if prio >= 3 else 'low'}"
    for a in allowed_labels:
        if str(a).lower() == cand.lower():
            return str(a)
    return ""


def full_prompt(task: TaskPlan,
                ordered_rows: Sequence[Dict[str, Any]],
                epoch_tags: Optional[Dict[str, str]] = None,
                slot_padding: bool = False,
                shared_context_rows: Optional[Sequence[Dict[str, Any]]] = None,
                disable_canonical_sort: bool = False
                ) -> Tuple[str, str]:
    # NOTE: row order is always preserved exactly as supplied.  The explicit
    # ``disable_canonical_sort`` flag documents control runs (context
    # permutation) that deliberately bypass any engine-side canonical
    # ordering; it is accepted so all callers share one prompt-builder API.
    tags = epoch_tags or {}
    ctx = ""
    if shared_context_rows:
        ctx_body = "\n".join(
            serialize_row_line(r, prefix="CTX")
            for r in shared_context_rows)
        ctx = (f"Shared table partition snapshot (read-only context, do NOT "
               f"output these CTX rows):\n{ctx_body}\n\n")
    body = "\n".join(
        serialize_row_line(r, epoch_tag=str(tags.get(str(r["rid"]), "")),
                           slot_padding=slot_padding)
        for r in ordered_rows)
    n_rows = len(ordered_rows)
    row_ids = ", ".join(str(r["rid"]) for r in ordered_rows)
    themes = themes_from_allowed(task.allowed_labels)
    if themes:
        user = (
            f"Task: Classify every row below independently into exactly one "
            f"theme.\n"
            f"Question: {task.label_question}\n"
            f"Themes: {_label_list(themes)}\n"
            f"Final labels combine your theme with the row's live "
            f"priority_band.\n\n"
            f"{ctx}Rows:\n{body}\n\n"
            f'Second field: output 1 if status == "critical" else 0.\n'
            f'IMPORTANT: Rows may have different themes; classify EACH row '
            f'using only its own row content. Include EVERY ONE of the '
            f'{n_rows} rows ({row_ids}); skip none.\n'
            'Reply with ONE minified single-line JSON object (no markdown, '
            'no spaces/newlines, summary <=8 words): '
            '{"rows":{"<rid>":["<theme>",<1 or 0>]},"summary":"<brief>"}'
        )
    else:
        user = (
            f"Task: For every row below, determine its semantic label.\n"
            f"Question: {task.label_question}\n"
            f"Allowed labels: {_label_list(task.allowed_labels)}\n\n"
            f"{ctx}Rows:\n{body}\n\n"
            f'Also compute flag = true iff (label == "{task.positive_label}" '
            f'and priority >= 3) or status == "critical".\n'
            f'IMPORTANT: Include EVERY ONE of the {n_rows} rows ({row_ids}); '
            'skip none.\n'
            'Reply with ONE minified single-line JSON object (no markdown, '
            'no spaces/newlines, summary <=8 words): '
            '{"rows":{"<rid>":["<label>",<1 or 0>]},"summary":"<brief>"}'
        )
    return SYSTEM_PROMPT, user


def build_full_prompt(task: TaskPlan,
                      ordered_rows: Sequence[Dict[str, Any]],
                      epoch_tags: Optional[Dict[str, str]] = None,
                      slot_padding: bool = False,
                      shared_context_rows: Optional[Sequence[Dict[str, Any]]] = None,
                      disable_canonical_sort: bool = False
                      ) -> str:
    _sys, user = full_prompt(
        task, ordered_rows, epoch_tags=epoch_tags,
        slot_padding=slot_padding, shared_context_rows=shared_context_rows,
        disable_canonical_sort=disable_canonical_sort)
    return user


def build_eval_prompt(task: TaskPlan,
                      ordered_rows: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
    return full_prompt(task, ordered_rows)


def build_patch_prompt(task: TaskPlan,
                       changed_rows: Sequence[Dict[str, Any]],
                       removed_rids: Sequence[str] = (),
                       cached_synthesis: Optional[Dict[str, Any]] = None) -> str:
    """Clean row-isolated residual JSON delta-patch prompt.

    Intentional properties (fixing 170f7181's 2/72-row drift):
      * No cached synthesis / flagged_count / category_counts context.
      * No removed-row or cached-state framing.
      * Per-row instructions, flag rule, row serialization and output schema
        are byte-identical to ``full_prompt`` applied to ONLY the dirty rows.
    ``removed_rids`` and ``cached_synthesis`` are accepted for call-site
    compatibility but are deliberately NOT rendered into the prompt.
    """
    _sys, user = full_prompt(task, changed_rows)
    return user


def estimate_prompt_tokens(system: str, prompt: str) -> int:
    return estimate_tokens(system) + estimate_tokens(prompt)


# ---------------------------------------------------------------------------
# Round 4: Adaptive Shared-Prefix Micro-View Execution (PrefixBatch-IVM)
# ---------------------------------------------------------------------------

PREFIXBATCH_PROMPT_VERSION = "lcivm-prefixbatch-v1"
_PREFIX_PAD_SUFFIXES: Dict[str, str] = {}


def set_prefix_pad_suffix(db_key: str, suffix: str) -> None:
    _PREFIX_PAD_SUFFIXES[str(db_key)] = str(suffix)


def clear_prefix_pad_suffixes() -> None:
    _PREFIX_PAD_SUFFIXES.clear()


def _shared_prefix_core(task: TaskPlan) -> str:
    """Task/DB-invariant rubric + schema + output contract shared by every
    micro-batch request.  Contains NO row ids, row counts, cohort names,
    [EPOCH] tags or session tags so consecutive requests share KV blocks."""
    themes = themes_from_allowed(task.allowed_labels)
    if themes:
        return (
            f"Task: Classify every row independently into exactly one theme.\n"
            f"Question: {task.label_question}\n"
            f"Themes: {_label_list(themes)}\n"
            f"Final labels combine your theme with the row's live priority_band.\n"
            f'Second field: output 1 if status == "critical" else 0.\n'
            f"IMPORTANT: Rows may have different themes; classify EACH row "
            f"using only its own row content.\n"
            f'Reply with ONE minified single-line JSON object (no markdown, '
            f'no spaces/newlines, summary <=8 words): '
            f'{{"rows":{{"<rid>":["<theme>",<1 or 0>]}},"summary":"<brief>"}}'
        )
    return (
        f"Task: For every row below, determine its semantic label.\n"
        f"Question: {task.label_question}\n"
        f"Allowed labels: {_label_list(task.allowed_labels)}\n"
        f'Also compute flag = true iff (label == "{task.positive_label}" '
        f'and priority >= 3) or status == "critical".\n'
        f"IMPORTANT: Classify EACH row using only its own row content.\n"
        f'Reply with ONE minified single-line JSON object (no markdown, '
        f'no spaces/newlines, summary <=8 words): '
        f'{{"rows":{{"<rid>":["<label>",<1 or 0>]}},"summary":"<brief>"}}'
    )


def _fallback_block16_pad(db_key: str, core: str) -> str:
    if db_key in _PREFIX_PAD_SUFFIXES:
        return _PREFIX_PAD_SUFFIXES[db_key]
    # Deterministic approximate block-16 alignment for CPU smoke/tests (real
    # GPU preflight overwrites with an exact tokenizer-calibrated suffix).
    cur = estimate_prompt_tokens(SYSTEM_PROMPT, core)
    r = (16 - (cur % 16)) % 16
    return "".join(" data" for _ in range(r))


def shared_task_prefix(task: TaskPlan) -> str:
    core = _shared_prefix_core(task)
    return core + _fallback_block16_pad(task.db_key, core)


def calibrate_prefix_pad_suffix(db_key: str, task: TaskPlan,
                                tokenizer: Any) -> Dict[str, Any]:
    """Compute an exact block-16 aligned filler suffix with the real BPE
    tokenizer applied to the served chat template.  Stored out-of-band."""
    core = _shared_prefix_core(task)
    best_suffix = ""
    best_tokens = -1
    if tokenizer is None:
        suffix = _fallback_block16_pad(db_key, core)
        return {"db_key": db_key, "suffix": suffix, "aligned": False,
                "tokenizer": "approx"}
    candidates = []
    for r in range(0, 49):
        for extra in ("", " a", " 1", " x"):
            candidates.append("".join(" data" for _ in range(r)) + extra)
    for suffix in candidates:
        content = core + suffix
        try:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": content}]
            if getattr(tokenizer, "chat_template", None):
                rendered = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True)
                n_tok = len(tokenizer(rendered,
                                      add_special_tokens=False)["input_ids"])
            else:
                n_tok = len(tokenizer(SYSTEM_PROMPT + content,
                                      add_special_tokens=False)["input_ids"])
        except Exception:
            continue
        if best_tokens < 0 or suffix == "":
            best_tokens = n_tok
        if n_tok % 16 == 0:
            best_suffix = suffix
            best_tokens = n_tok
            break
    if not best_suffix:
        # Fallback: closest achievable by estimated tokens.
        cur = estimate_prompt_tokens(SYSTEM_PROMPT, core)
        best_suffix = "".join(" data" for _ in range((16 - cur % 16) % 16))
    _PREFIX_PAD_SUFFIXES[str(db_key)] = best_suffix
    return {"db_key": str(db_key), "suffix": best_suffix,
            "prefix_tokens": int(max(0, best_tokens)),
            "aligned": bool(best_tokens > 0 and best_tokens % 16 == 0),
            "tokenizer": "bpe_chat_template"}


def microview_prompt(task: TaskPlan,
                     batch_rows: Sequence[Dict[str, Any]],
                     batch_idx: int = 0,
                     n_batches: int = 1,
                     epoch_tags: Optional[Dict[str, str]] = None,
                     slot_padding: bool = False
                     ) -> Tuple[str, str]:
    """Build [Shared_System_Schema_Rubric || MicroBatch_b] request.

    The shared prefix is byte-identical across all micro-batches and all
    queries for the same DB rubric, maximizing stock-vLLM block-16 APC hits.
    """
    prefix = shared_task_prefix(task)
    tags = epoch_tags or {}
    body = "\n".join(
        serialize_row_line(r, epoch_tag=str(tags.get(str(r["rid"]), "")),
                           slot_padding=slot_padding)
        for r in batch_rows)
    n_rows = len(batch_rows)
    row_ids = ", ".join(str(r["rid"]) for r in batch_rows)
    tail = (
        f"\n\nRows:\n"
        f"{body}\n\n"
        f"Include EVERY ONE of the {n_rows} rows ({row_ids}); skip none. "
        f"Use each row's numeric rid ({row_ids}) as its JSON object key, "
        f"never the placeholder text. "
        f"Reply with ONE minified single-line JSON object using the schema above."
    )
    return SYSTEM_PROMPT, prefix + tail


def _owned_rows(task, rows, raw, info, audit, index, retry, kind, error):
    """Validate one response against its own request before any merge."""
    priorities = {str(r["rid"]): r.get("priority", 1) for r in rows}
    expected = set(priorities)
    observed = set(info.get("observed_ids", ())) | {str(k) for k in raw}
    duplicates = set(info.get("duplicate_ids", ()))
    accepted = {}
    for key, value in raw.items():
        rid = str(key)
        if rid in accepted:
            duplicates.add(rid)
            del accepted[rid]
        if error or rid not in expected or rid in duplicates:
            continue
        label = resolve_theme_label(value.get("label", ""), task.allowed_labels,
                                    priorities[rid])
        if label:
            accepted[rid] = {"label": label, "flag": bool(value.get("flag", False))}
    audit.append(dict(kind=kind, batch=index, retry=retry,
                      requested=sorted(expected), observed=sorted(observed),
                      accepted=sorted(accepted), extra=sorted(observed - expected),
                      duplicate=sorted(duplicates), missing=sorted(expected - accepted.keys()),
                      backend_error=bool(error)))
    return accepted


def _validate_inputs(rows):
    if len({str(r["rid"]) for r in rows}) != len(rows):
        raise ValueError("A request plan must assign each row ID exactly once")


def probe_microviews_with_retry(
        backend: Any, task: TaskPlan,
        rows_serial: Sequence[Dict[str, Any]],
        batch_size: int, kind: str = "full", max_tokens: int = 256,
        salt: str = "", meta: Optional[Dict[str, Any]] = None,
        parse_fn: Any = None, allow_retry: bool = True,
        prompt_options: Optional[Dict[str, Any]] = None
        ) -> Dict[str, Any]:
    """Dispatch ceil(len(rows)/b) concurrent micro-view requests and merge
    their parsed row maps, with one deterministic missing-row retry per
    micro-batch (applied identically to every method)."""
    from .models import ProbeRequest
    b = max(1, int(batch_size))
    rows_list = list(rows_serial)
    _validate_inputs(rows_list)
    parser = parse_fn or parse_row_map
    opts = dict(prompt_options or {})
    base_meta = dict(meta or {})
    chunks = [rows_list[i:i + b] for i in range(0, len(rows_list), b)]
    if not chunks:
        chunks = [[]]
    required = {str(r["rid"]) for r in rows_list}

    batch_audit = []

    def _dispatch(items: Sequence[Tuple[int, int, Sequence[Dict[str, Any]], str]]
                  ) -> List[Any]:
        # each item: (batch_idx, retry, rows, correction_suffix)
        if not items:
            return []
        reqs = []
        # Query helpers expect backend.probe(req); build requests explicitly so
        # probe_many can overlap all micro-batches concurrently.
        for batch_idx, retry, rows, suffix in items:
            sysp, userp = microview_prompt(
                task, rows, batch_idx=batch_idx, n_batches=len(chunks), **opts)
            if suffix:
                userp = userp + suffix
            m = dict(base_meta)
            m["microview_batch_index"] = int(batch_idx)
            m["microview_n_batches"] = int(len(chunks))
            m["microview_batch_size"] = int(b)
            m["microview_retry"] = int(retry)
            reqs.append(ProbeRequest(
                prompt=userp, system=sysp, kind=kind,
                max_tokens=int(max_tokens), temperature=0.0, salt=salt, meta=m))
        if len(reqs) == 1:
            return [backend.probe(reqs[0])]
        results = list(backend.probe_many(reqs))
        if len(results) != len(reqs):
            raise ValueError("Backend must return one ordered response per batch")
        return results

    def _parse_batch(res: Any, rows: Sequence[Dict[str, Any]], index: int, retry: int
                     ) -> Tuple[Dict[str, Dict[str, Any]], str, Dict[str, Any]]:
        raw_map, summary, info = parser(res.text, task.allowed_labels)
        owned = _owned_rows(task, rows, raw_map, info, batch_audit, index, retry,
                            kind, res.error)
        return owned, summary, info

    # Primary dispatch: all micro-batches concurrently.
    primary_res = _dispatch([(i, 0, ch, "") for i, ch in enumerate(chunks)])
    probes = list(primary_res)
    parsed: Dict[str, Dict[str, Any]] = {}
    summary = ""
    infos = []
    batch_missing: List[Tuple[int, List[Dict[str, Any]]]] = []
    for i, (ch, res) in enumerate(zip(chunks, primary_res)):
        p_i, s_i, info_i = _parse_batch(res, ch, i, 0)
        if parsed.keys() & p_i.keys():
            raise ValueError("Two batches claimed the same input")
        parsed.update(p_i)
        if s_i and not summary:
            summary = s_i
        infos.append(info_i)
        missing_rows = [r for r in ch if str(r["rid"]) not in p_i]
        if missing_rows:
            batch_missing.append((i, missing_rows))
    retries = 0
    if batch_missing and allow_retry:
        retry_items = []
        for i, mrows in batch_missing:
            miss_ids = ", ".join(str(r["rid"]) for r in mrows)
            correction = (
                f"\nCORRECTION: Your previous response omitted rows {miss_ids}. "
                f"Reply again with ONE complete JSON object containing exactly "
                f"these {len(mrows)} rows ({miss_ids}); same schema and instructions.")
            retry_items.append((i, 1, mrows, correction))
        retry_res = _dispatch(retry_items)
        probes.extend(retry_res)
        retries = 1 if retry_res else 0
        for (i, _retry, mrows, _suf), res2 in zip(retry_items, retry_res):
            p2, _s2, _i2 = _parse_batch(res2, mrows, i, 1)
            for rid_s, val in p2.items():
                if rid_s in {str(r["rid"]) for r in mrows} and rid_s not in parsed:
                    parsed[rid_s] = val
    prompt_tokens = sum(int(p.prompt_tokens) for p in probes)
    completion_tokens = sum(int(p.completion_tokens) for p in probes)
    cached_tokens = sum(int(p.cached_tokens) for p in probes)
    errors = [p.error for p in probes if p.error]
    still_missing = sorted(required - set(parsed.keys()),
                           key=lambda x: (len(str(x)), str(x)))
    return {
        "parsed": parsed, "summary": summary, "info": infos[0] if infos else {},
        "probes": probes, "retries": retries,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "cached_tokens": int(cached_tokens),
        "batch_audit": batch_audit,
        "ok": not errors and not still_missing, "error": ";".join(errors)[:300],
        "missing": still_missing,
        "n_required": len(required), "n_returned": len(parsed),
        "micro_batches": len(chunks),
        "micro_batch_size": b,
        "primed_prefix": False,
    }


# ---------------------------------------------------------------------------
# Parsing (no regex)
# ---------------------------------------------------------------------------

def _sanitize_json_text(s: str) -> str:
    """Deterministic structural repair for near-valid LLM JSON (no regex).

    Fixes two common generation glitches observed at long row counts:
      * stray quotes emitted after a literal outside a string, e.g.
        ``["other",0"]`` -> ``["other",0]``;
      * trailing commas before ``]``/``}``.
    """
    out: List[str] = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                j = len(out) - 1
                while j >= 0 and out[j].isspace():
                    j -= 1
                prev = out[j] if j >= 0 else ""
                if prev == "" or prev in "{[,:":
                    in_str = True
                    out.append(ch)
                # else: stray quote outside a string -> drop
            else:
                out.append(ch)
    joined = "".join(out)
    out2: List[str] = []
    in_str = False
    esc = False
    n = len(joined)
    for i, ch in enumerate(joined):
        if in_str:
            out2.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == ",":
                j = i + 1
                while j < n and joined[j].isspace():
                    j += 1
                if j < n and joined[j] in "]}":
                    continue
            if ch == '"':
                in_str = True
            out2.append(ch)
    return "".join(out2)


def _balanced_prefix(s: str, start: int) -> str:
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return ""


def _quote_bare_numeric_keys(s: str) -> str:
    out: List[str] = []
    in_str = False
    esc = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch in "{,":
            out.append(ch)
            i += 1
            j = i
            while j < n and s[j].isspace():
                out.append(s[j])
                j += 1
            k = j
            if k < n and (s[k].isdigit() or s[k] == "-"):
                k2 = k + 1
                while k2 < n and s[k2].isdigit():
                    k2 += 1
                m = k2
                while m < n and s[m].isspace():
                    m += 1
                if m < n and s[m] == ":":
                    out.append('"')
                    out.append(s[k:k2])
                    out.append('"')
                    i = k2
                    continue
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


class _JSONObject(dict):
    """Keep duplicate keys visible instead of silently taking the last label."""
    def __init__(self, pairs):
        super().__init__()
        self.duplicates = set()
        for key, value in pairs:
            if key in self:
                self.duplicates.add(key)
            self[key] = value


def _extract_json(text: str) -> Tuple[Dict[str, Any], bool]:
    s = str(text or "")
    start = s.find("{")
    if start < 0:
        return {}, False
    end = s.rfind("}")
    candidates: List[str] = []
    if end > start:
        candidates.append(s[start:end + 1])
    bp = _balanced_prefix(s, start)
    if bp and bp not in candidates:
        candidates.append(bp)
    for chunk in candidates:
        try:
            obj = json.loads(chunk, object_pairs_hook=_JSONObject)
            if isinstance(obj, dict):
                return obj, False
        except Exception:
            pass
    for chunk in candidates:
        for repaired_s in (_sanitize_json_text(chunk),
                           _sanitize_json_text(_quote_bare_numeric_keys(chunk)),
                           _quote_bare_numeric_keys(chunk)):
            try:
                obj = json.loads(repaired_s, object_pairs_hook=_JSONObject)
                if isinstance(obj, dict):
                    return obj, True
            except Exception:
                continue
    return {}, False


def _norm_key(raw: Any) -> str:
    ks = str(raw or "").strip().strip('"').strip("'")
    low = ks.lower()
    for pref in ("row", "rid"):
        if low.startswith(pref):
            rest = ks[len(pref):]
            stripped = rest.strip().strip('"').strip("'")
            if (stripped and (stripped[0].isdigit() or stripped[0] == "-")
                    and (rest == "" or rest[0] in " _:-" or rest[0].isdigit())):
                ks = stripped
                break
    ks = ks.strip().strip('"').strip("'")
    return ks


def _norm_flag(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(int(v))
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y"):
        return True
    if s in ("0", "false", "no", "n"):
        return False
    return None


def normalize_label(raw: Any, allowed_labels: Sequence[str]) -> str:
    s = str(raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    allowed = {str(a).strip().lower().replace(" ", "_").replace("-", "_"): str(a)
               for a in allowed_labels}
    if s in allowed:
        return allowed[s]
    for key, original in allowed.items():
        if s == key.replace("_", ""):
            return original
    # Models occasionally emit numeric class shorthand for binary label sets
    # (e.g. [0,0] meaning [non-positive-label, flag=0]).  In every lineagecache
    # adapter allowed_labels[0] is the positive label and allowed_labels[1] the
    # alternative; map 1 -> positive, 0 -> alternative deterministically.
    if len(allowed_labels) == 2 and isinstance(raw, (int, float, bool)):
        try:
            code = int(raw)
        except Exception:
            code = -1
        if code == 1:
            return str(allowed_labels[0])
        if code == 0:
            return str(allowed_labels[1])
    if len(allowed_labels) == 2 and s in ("0", "1"):
        return str(allowed_labels[0]) if s == "1" else str(allowed_labels[1])
    return ""


def parse_row_map(text: str, allowed_labels: Sequence[str]
                  ) -> Tuple[Dict[str, Dict[str, Any]], str, Dict[str, Any]]:
    obj, repaired = _extract_json(text)
    info = {"json_ok": bool(obj), "json_repaired": bool(repaired),
            "n_rows_raw": 0, "n_keys_normalized": 0}
    raw_rows = obj.get("rows") if isinstance(obj, dict) else None
    if raw_rows is None and isinstance(obj, dict) and "row_assessments" in obj:
        raw_rows = obj.get("row_assessments")
    if raw_rows is None and isinstance(obj, dict):
        if obj and all(isinstance(v, (list, dict)) for v in obj.values()):
            raw_rows = obj
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_rows, dict):
        ambiguous = {_norm_key(k) for k in getattr(raw_rows, "duplicates", ())}
        observed = set()
        for key, value in raw_rows.items():
            normalized = _norm_key(key)
            if normalized in observed or getattr(value, "duplicates", ()):
                ambiguous.add(normalized)
            observed.add(normalized)
        if ({"rows", "row_assessments"} & getattr(obj, "duplicates", set())
                or ("rows" in obj and "row_assessments" in obj)):
            ambiguous.update(observed)
        info["observed_ids"] = sorted(observed)
        info["duplicate_ids"] = sorted(ambiguous)
        for rid, val in raw_rows.items():
            ks = _norm_key(rid)
            if not ks or ks in ambiguous:
                continue
            label = None
            flag = None
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                raw_lab = val[0]
                flag = _norm_flag(val[-1])
                label = normalize_label(raw_lab, allowed_labels)
                if not label:
                    themes = themes_from_allowed(allowed_labels)
                    if themes:
                        s_lab = (str(raw_lab or "").strip().lower()
                                 .replace(" ", "_").replace("-", "_"))
                        for th in themes:
                            if s_lab == str(th).lower() or s_lab == str(th).lower().replace("_", ""):
                                label = str(th)
                                break
            elif isinstance(val, dict):
                raw_lab = val.get("label", val.get("theme", ""))
                label = normalize_label(raw_lab, allowed_labels)
                if not label:
                    themes = themes_from_allowed(allowed_labels)
                    if themes:
                        s_lab = (str(raw_lab or "").strip().lower()
                                 .replace(" ", "_").replace("-", "_"))
                        for th in themes:
                            if s_lab == str(th).lower() or s_lab == str(th).lower().replace("_", ""):
                                label = str(th)
                                break
                flag = _norm_flag(val.get("flag", val.get("risky", None)))
            if label and flag is not None:
                out[ks] = {"label": label, "flag": bool(flag)}
        info["n_keys_normalized"] = len(out)
    info["n_rows_raw"] = len(out)
    summary = str(obj.get("summary", obj.get("brief_summary", "")))[:240]
    return out, summary, info


def parse_patch(text: str, allowed_labels: Sequence[str]
                ) -> Tuple[Dict[str, Dict[str, Any]], str, Dict[str, Any]]:
    rows, summary, info = parse_row_map(text, allowed_labels)
    obj, _repaired = _extract_json(text)
    removed = obj.get("removed", [])
    if not isinstance(removed, list):
        removed = []
    info["removed"] = [str(x) for x in removed]
    return rows, summary, info


def probe_rows_with_retry(backend: Any, task: TaskPlan,
                          rows_serial: Sequence[Dict[str, Any]],
                          kind: str = "full", max_tokens: int = 512,
                          salt: str = "", meta: Optional[Dict[str, Any]] = None,
                          prompt_options: Optional[Dict[str, Any]] = None,
                          parse_fn: Any = None, allow_retry: bool = True,
                          required_rids: Optional[Sequence[Any]] = None
                          ) -> Dict[str, Any]:
    """Probe the LLM for a row JSON map with one deterministic missing-row retry.

    Applied identically to every method (including the fresh oracle) so that
    row coverage does not systematically favour or penalise a cache method.
    """
    from .models import ProbeRequest
    opts = dict(prompt_options or {})
    parser = parse_fn or parse_row_map
    _validate_inputs(rows_serial)
    required = set(str(x) for x in (required_rids
                                    if required_rids is not None
                                    else [r["rid"] for r in rows_serial]))
    base_meta = dict(meta or {})

    batch_audit = []

    def _call(rows: Sequence[Dict[str, Any]], suffix: str = "",
              retry: int = 0) -> Tuple[Any, Dict[str, Dict[str, Any]], str, Dict[str, Any]]:
        prompt = build_full_prompt(task, rows, **opts)
        if suffix:
            prompt = prompt + suffix
        m = dict(base_meta)
        if retry:
            m["retry"] = int(retry)
        req = ProbeRequest(
            prompt=prompt, system=SYSTEM_PROMPT, kind=kind,
            max_tokens=int(max_tokens), temperature=0.0, salt=salt, meta=m)
        res = backend.probe(req)
        parsed_raw, summary, info = parser(res.text, task.allowed_labels)
        parsed = _owned_rows(task, rows, parsed_raw, info, batch_audit, 0, retry,
                             kind, res.error)
        return res, parsed, summary, info

    res, parsed, summary, info = _call(rows_serial)
    probes = [res]
    retries = 0
    missing = sorted(required - set(parsed.keys()), key=lambda x: (len(str(x)), str(x)))
    if missing and allow_retry:
        missing_set = set(missing)
        missing_rows = [r for r in rows_serial
                        if str(r["rid"]) in missing_set]
        if missing_rows:
            correction = (
                f"\nCORRECTION: Your previous response omitted rows "
                f"{', '.join(missing)}. Reply again with ONE complete JSON "
                f"object containing exactly these {len(missing_rows)} rows "
                f"({', '.join(str(r['rid']) for r in missing_rows)}); same "
                f"schema and instructions.")
            res2, parsed2, _sum2, _info2 = _call(missing_rows, correction, 1)
            probes.append(res2)
            retries = 1
            for rid_s, val in parsed2.items():
                if rid_s in missing_set and rid_s not in parsed:
                    parsed[rid_s] = val
    prompt_tokens = sum(int(p.prompt_tokens) for p in probes)
    completion_tokens = sum(int(p.completion_tokens) for p in probes)
    cached_tokens = sum(int(p.cached_tokens) for p in probes)
    errors = [p.error for p in probes if p.error]
    still_missing = sorted(required - set(parsed.keys()),
                           key=lambda x: (len(str(x)), str(x)))
    return {
        "parsed": parsed, "summary": summary, "info": info,
        "probes": probes, "retries": retries,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "cached_tokens": int(cached_tokens),
        "batch_audit": batch_audit,
        "ok": not errors and not still_missing,
        "error": ";".join(errors)[:300],
        "missing": still_missing,
        "n_required": len(required),
        "n_returned": len(parsed),
    }


# ---------------------------------------------------------------------------
# Deterministic synthesis from per-row assessments
# ---------------------------------------------------------------------------

def make_synthesis(row_assessments: Dict[str, Dict[str, Any]],
                   rows: Sequence[Dict[str, Any]],
                   allowed_labels: Sequence[str],
                   summary: str = "") -> Dict[str, Any]:
    by_rid = {str(r["rid"]): r for r in rows}
    counts: Dict[str, int] = {str(l): 0 for l in allowed_labels}
    flagged: List[Tuple[int, str]] = []
    flagged_count = 0
    for rid, assessment in row_assessments.items():
        label = str(assessment.get("label", ""))
        if label in counts:
            counts[label] += 1
        if bool(assessment.get("flag", False)):
            flagged_count += 1
            row = by_rid.get(str(rid), {})
            try:
                prio = int(row.get("priority", 1))
            except Exception:
                prio = 1
            flagged.append((-prio, str(rid)))
    flagged.sort()
    top_ids = [rid for _, rid in flagged[:3]]
    if not summary:
        summary = (
            f"Flagged {flagged_count} of {len(rows)} rows; category counts "
            + ", ".join(f"{k}={counts[k]}" for k in sorted(counts))
            + "."
        )
    return {
        "flagged_count": int(flagged_count),
        "top_flagged_ids": top_ids,
        "category_counts": {k: int(counts[k]) for k in sorted(counts)},
        "brief_summary": str(summary)[:240],
    }


def canonical_output(row_assessments: Dict[str, Dict[str, Any]],
                     synthesis: Dict[str, Any]) -> Dict[str, Any]:
    rows = {}
    for rid in sorted(row_assessments.keys(), key=lambda x: (len(str(x)), str(x))):
        a = row_assessments[rid]
        rows[str(rid)] = {"label": str(a["label"]), "flag": bool(a["flag"])}
    syn = {
        "flagged_count": int(synthesis.get("flagged_count", 0)),
        "top_flagged_ids": [str(x) for x in synthesis.get("top_flagged_ids", [])],
        "category_counts": {str(k): int(v)
                            for k, v in sorted(synthesis.get("category_counts", {}).items())},
        "brief_summary": str(synthesis.get("brief_summary", ""))[:240],
    }
    return {"row_assessments": rows, "synthesis": syn}


def structural_signature(output: Dict[str, Any]) -> Tuple[Any, ...]:
    """Order- and summary-independent semantic signature.

    Used for oracle agreement / staleness verdicts.  The free-form one-sentence
    summary is kept in the canonical output but is not part of the structural
    cache-reuse claim (the deterministic counts/ids are).
    """
    ra = output.get("row_assessments", {}) if isinstance(output, dict) else {}
    syn = output.get("synthesis", {}) if isinstance(output, dict) else {}
    items = tuple(sorted(
        (str(k), str(v.get("label", "")), bool(v.get("flag", False)))
        for k, v in ra.items()))
    counts = tuple(sorted((str(k), int(v))
                          for k, v in (syn.get("category_counts", {}) or {}).items()))
    top = tuple(str(x) for x in (syn.get("top_flagged_ids", []) or []))
    return (items, int(syn.get("flagged_count", 0)), counts, top)


def rows_from_records(records: Sequence[RowRecord],
                      ordered_rids: Sequence[int]) -> List[Dict[str, Any]]:
    by_rid = {int(r.rid): r for r in records}
    out: List[Dict[str, Any]] = []
    for rid in ordered_rids:
        r = by_rid.get(int(rid))
        if r is None:
            continue
        out.append({
            "rid": int(r.rid), "text": r.text, "text2": r.text2,
            "detail_text": r.detail_text,
            "score": r.meta.get("score", 0.0),
            "priority": int(r.meta.get("priority", 1)),
            "status": str(r.meta.get("status", "active")),
        })
    return out
