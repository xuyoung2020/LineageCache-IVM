"""Offline semantic rubric definitions for the Round-3 real-prose workloads.

This module lives strictly on the offline workload/evaluator side.  It maps
real unstructured prose to a binary semantic axis and combines it with a live
mutable relational attribute (row priority >= 3) to produce four balanced
classes.  Runtime modules never import this module; the model must read live
rows and infer the joint rubric.

DB1 (`real_prose_fever`, FEVER gold-evidence validation subset): human-
annotated fact verification over Wikipedia evidence sentences — are the
evidence sentences SUPPORTS or REFUTES the claim?  The four final labels
combine the semantic relation (supports/refutes) with the live relational
priority band.  A third legacy ACL Anthology adapter (`aan_1`) remains
available for discovery diagnostics but is not selected on the serving path.

DB2 (`real_prose_multitable`, MultiNLI subset): human-annotated natural
language inference — does the context passage entail or contradict the claim?
"neutral" pairs are excluded so the task is a clean balanced binary axis.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

AAN_LABELS = ("lang_specific_high", "lang_specific_low",
              "general_high", "general_low")
REAL_PROSE_LABELS = ("entail_high", "entail_low",
                     "contradict_high", "contradict_low")
CONTRAST_LABELS = ("claim_a_high", "claim_a_low",
                   "claim_b_high", "claim_b_low")
FEVER_LABELS = ("supports_high", "supports_low",
                "refutes_high", "refutes_low")

AAN_RUBRIC = (
    "Read the paper title in text. Decide whether the paper's title targets "
    "one or more specific human languages other than English (naming a "
    "particular language or language family) — theme=lang_specific — or "
    "whether it proposes an English-only or language-independent method, "
    "task, or resource — theme=general. Judge the research target, not the "
    "language in which the title is written."
)

REAL_PROSE_RUBRIC = (
    "Read the context passage and the claim in text. Decide whether the "
    "context passage entails the claim (the claim logically follows from or "
    "is supported by the passage) — theme=entail — or contradicts the claim "
    "(the claim asserts something incompatible with or denied by the "
    "passage) — theme=contradict. Every row is one of these two cases."
)

CONTRAST_RUBRIC = (
    "Read the context passage and the two candidate claims, Claim A and "
    "Claim B, in text. Exactly one of the two candidate claims is logically "
    "entailed by (supported by) the context passage; the other is not. "
    "Decide which candidate is entailed: theme=claim_a if Claim A is "
    "entailed, or theme=claim_b if Claim B is entailed. Judge the logical "
    "relation between the context and each claim, not surface word overlap."
)

FEVER_RUBRIC = (
    "Read the Wikipedia evidence sentence(s) and the claim in text. Decide "
    "whether the evidence SUPPORTS the claim (the claim is true according to "
    "the evidence) — theme=supports — or REFUTES the claim (the claim is "
    "false or contradicted by the evidence) — theme=refutes. Judge the "
    "meaning of the evidence and claim, not surface word overlap."
)

SYNTH_RUBRIC = (
    "For EACH row independently, read its unstructured text and output "
    "theme=class_a or theme=class_b according to its content."
)

# Specific human languages and language families other than English.
_LANG_WORDS = set("""
arabic chinese mandarin cantonese japanese korean hindi urdu bengali tamil telugu marathi punjabi gujarati
kannada malayalam odia oriya assamese sinhala nepali tibetan burmese khmer lao thai vietnamese indonesian
malay javanese sundanese tagalog filipino cebuano hawaiian maori samoan tongan fijian
spanish french german italian portuguese catalan galician basque occitan romanian
russian polish czech slovak slovene slovenian croatian serbian bosnian macedonian bulgarian ukrainian
belarusian lithuanian latvian estonian finnish hungarian greek albanian icelandic irish welsh gaelic
breton cornish manx dutch frisian danish swedish norwegian
hebrew persian farsi dari pashto pashtun kurdish sorani armenian georgian azerbaijani
kazakh uzbek turkmen tajik kyrgyz mongolian tuvan
swahili yoruba igbo hausa zulu xhosa afrikaans amharic somali oromo malagasy shona tswana sesotho wolof
bambara fula quechua aymara guarani nahuatl navajo inuktitut ojibwe cree cherokee apache hopi
latin sanskrit pali avestan sumerian akkadian egyptian coptic gothic
bantu slavic romance germanic indo-european uralic turkic semitic dravidian austronesian austroasiatic
sino-tibetan tai-kadai niger-congo afro-asiatic koreanic japonic mongolic tungusic eskimo-aleut
na-dene algonquian siouan uto-aztecan mayan iroquoian creole pidgin
chichewa kinyarwanda kirundi luganda umbundu kimbundu lingala tigrinya afar sidamo
maltese luxembourgish faroese udmurt mari mordvin komi khanty mansia
haitian creole javanese sundanese balinese bugis acehnese minangkabau
aymara guarani quechua mapudungun
""".split())
# Exclude words that are common English / generic methodological terms.
_LANG_WORDS -= {"mandarin", "romance", "creole", "pidgin", "latin", "gothic"}
# Keep Latin as a specific language via explicit phrase handling below.

_LANG_PHRASES = (
    "ancient greek", "modern greek", "old french", "middle high german",
    "standard arabic", "modern standard arabic", "mandarin chinese",
    "classical chinese", "classical arabic", "brazilian portuguese",
    "european portuguese", "american sign language", "british sign language",
    "latin language", "old church slavonic", "church slavonic",
    "middle egyptian", "ancient egyptian", "old norse", "old irish",
    "classical greek", "koine greek", "biblical hebrew", "modern hebrew",
    "classical tibetan", "old japanese", "classical japanese",
    "modern standard chinese", "haitian creole", "cabo verdean",
    "indian languages", "european languages", "asian languages",
    "african languages", "romance languages", "germanic languages",
    "slavic languages", "turkic languages", "uralic languages",
    "semitic languages", "dravidian languages", "austronesian languages",
    "sino-tibetan languages", "bantu languages", "niger-congo languages",
    "afro-asiatic languages", "indo-european languages",
)

# Phrases that contain language-like words but do NOT name a specific
# non-English human language target.
_LANG_EXCLUDE = (
    "natural language", "programming language", "formal language",
    "language model", "language models", "target language",
    "source language", "foreign language", "second language",
    "language learning", "language acquisition", "language teaching",
    "language engineering", "language technology", "language processing",
    "language understanding", "language generation", "language translation",
    "english language", "spoken language", "written language",
    "body language", "language change", "language variation",
    "language evolution", "language documentation", "language policy",
    "language planning", "language resources", "language learners",
    "language learner", "human language", "multiple languages",
    "two languages", "other languages", "different languages",
    "cross language", "cross-language", "language pairs", "language pair",
    "language independent", "language-independent", "language specific",
    "language-specific", "latin alphabet", "latin script",
    "old english", "middle english", "american english",
    "british english", "australian english", "non-english",
)

_LANG_WORD_RE_CACHE: Dict[str, Any] = {}


def _words_lower(text: str) -> List[str]:
    out: List[str] = []
    buf: List[str] = []
    for ch in str(text or "").lower():
        if ch.isalpha() or ch.isdigit():
            buf.append(ch)
        else:
            if buf:
                out.append("".join(buf))
                buf = []
    if buf:
        out.append("".join(buf))
    return out


def aan_language_specific(title: str) -> bool:
    """World-knowledge semantic predicate for DB1 titles (offline gold)."""
    low = " " + " ".join(str(title or "").lower().split()) + " "
    for ex in _LANG_EXCLUDE:
        if (" " + ex + " ") in low:
            return False
    for ph in _LANG_PHRASES:
        if (" " + ph + " ") in low:
            return True
    ws = set(_words_lower(title))
    if "latin" in ws and "latin alphabet" not in low and "latin script" not in low:
        return True
    if ws & _LANG_WORDS:
        return True
    return False


def aan_semantic(title: str) -> str:
    return "lang_specific" if aan_language_specific(title) else "general"


def real_prose_semantic(human_label: Any) -> str:
    lab = str(human_label or "").strip().lower()
    if lab in ("entail", "entailment", "0"):
        return "entail"
    if lab in ("contradict", "contradiction", "2"):
        return "contradict"
    return ""

def contrast_semantic(gold_theme: Any) -> str:
    s = str(gold_theme or "").strip().lower()
    if s in ("claim_a", "a", "0"):
        return "claim_a"
    if s in ("claim_b", "b", "1"):
        return "claim_b"
    return ""


def fever_semantic(human_label: Any) -> str:
    s = "" if human_label is None else str(human_label).strip().lower()
    if s in ("supports", "support", "supported", "1", "true"):
        return "supports"
    if s in ("refutes", "refute", "refuted", "0", "false"):
        return "refutes"
    return ""


def combine_label(semantic: str, priority: Any) -> str:
    try:
        prio = int(priority)
    except Exception:
        prio = 1
    bucket = "high" if prio >= 3 else "low"
    return f"{str(semantic).strip().lower()}_{bucket}"


def labels_for_db(db_key: str) -> Tuple[str, ...]:
    if db_key == "aan_1":
        return AAN_LABELS
    if db_key == "real_prose_multitable":
        return REAL_PROSE_LABELS
    if db_key == "real_prose_fever":
        return FEVER_LABELS
    if db_key == "real_prose_contrast":
        return CONTRAST_LABELS
    return ("class_a_high", "class_a_low", "class_b_high", "class_b_low")


def rubric_for_db(db_key: str) -> str:
    if db_key == "aan_1":
        return AAN_RUBRIC
    if db_key == "real_prose_multitable":
        return REAL_PROSE_RUBRIC
    if db_key == "real_prose_fever":
        return FEVER_RUBRIC
    if db_key == "real_prose_contrast":
        return CONTRAST_RUBRIC
    return SYNTH_RUBRIC


def themes_for_db(db_key: str) -> Tuple[str, str]:
    if db_key == "aan_1":
        return ("lang_specific", "general")
    if db_key == "real_prose_multitable":
        return ("entail", "contradict")
    if db_key == "real_prose_fever":
        return ("supports", "refutes")
    if db_key == "real_prose_contrast":
        return ("claim_a", "claim_b")
    return ("class_a", "class_b")


def theme_from_label(label: Any) -> str:
    s = str(label or "").strip().lower()
    for suf in ("_high", "_low"):
        if s.endswith(suf):
            return s[:-len(suf)]
    return s


def semantic_from_db(db_key: str, row: Any) -> str:
    """Offline semantic axis for a RowRecord (or serialized dict)."""
    if isinstance(row, dict):
        if "semantic" in row and row.get("semantic"):
            return str(row.get("semantic"))
        text = str(row.get("text", ""))
    else:
        hidden = getattr(row, "hidden", None) or {}
        if hidden.get("semantic"):
            return str(hidden["semantic"])
        text = str(getattr(row, "text", ""))
        semc = getattr(row, "semantic_class", "")
        if semc:
            return str(semc)
    if db_key == "aan_1":
        return aan_semantic(text)
    if db_key == "real_prose_multitable":
        return ""
    if db_key == "real_prose_contrast":
        return ""
    return ""


# ---------------------------------------------------------------------------
# Legacy shallow keyword heuristic (kept for tests/back-compat; NOT the
# adversarial rubric baseline, which lives in rubric_regex.py).
# ---------------------------------------------------------------------------

_TRANSLATION_HINTS = ("translation",)
_DIALOGUE_HINTS = ("dialogue", "speech")


def keyword_heuristic_label(db_key: str, text: str, priority: Any) -> str:
    low = str(text or "").lower()
    if db_key == "aan_1":
        sem = "lang_specific" if any(w in low for w in _TRANSLATION_HINTS) else "general"
    elif db_key == "real_prose_multitable":
        sem = "contradict" if any(w in low for w in (" not ", "n't", "no ", "never")) else "entail"
    else:
        sem = "class_a" if len(low) % 2 == 0 else "class_b"
    return combine_label(sem, priority)


def keyword_heuristic_metrics(db_key: str,
                              rows: Sequence[Dict[str, Any]],
                              gold: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    return _score_labels(
        [keyword_heuristic_label(db_key, " ".join(
            str(r.get(k, "")) for k in ("text", "text2", "detail_text")),
            r.get("priority", 1)) for r in rows],
        [str(g.get("label", "")) for g in gold],
        labels_for_db(db_key),
    )


def _score_labels(pred: Sequence[str], gold: Sequence[str],
                  allowed: Sequence[str]) -> Dict[str, float]:
    n = len(gold)
    if n == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "n": 0.0}
    correct = sum(1 for p, g in zip(pred, gold) if str(p) == str(g))
    f1s = []
    for lab in allowed:
        tp = sum(1 for p, g in zip(pred, gold) if str(p) == lab and str(g) == lab)
        fp = sum(1 for p, g in zip(pred, gold) if str(p) == lab and str(g) != lab)
        fn = sum(1 for p, g in zip(pred, gold) if str(p) != lab and str(g) == lab)
        prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return {"accuracy": float(correct) / float(n),
            "macro_f1": float(sum(f1s) / max(1, len(f1s))),
            "n": float(n)}
