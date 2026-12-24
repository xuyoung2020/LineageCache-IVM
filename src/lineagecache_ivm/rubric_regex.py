"""Honest offline adversarial rubric regex baseline (domain-hardened).

This module is strictly a *baseline*, never a runtime shortcut: it receives
only the same prompt-visible structured + unstructured row fields as every
other method, predicts a semantic theme, and the engine performs the identical
deterministic live-priority composition as for the LLM.  The Round-5 DB1
(`real_prose_fever`) matcher is a domain-hardened adversarial fact-
verification heuristic: it computes claim/evidence lexical overlap and
applies negation-mismatch, numeric/date-mismatch, and antonym/relation
gazetteer cues over the evidence sentence(s) and claim.  It is a strong but
non-semantic baseline (never used by the engine at runtime).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Sequence

# ---------------------------------------------------------------------------
# DB1 (aan_1): methodology scope -- language-specific vs language-general.
# 18 lines enumerating rubric terms / synonyms (no world-language gazetteer).
# ---------------------------------------------------------------------------
_AAN_LANGUAGE_SCOPE_LINES = (
    r"\blanguage[- ]specific\b",
    r"\blanguage[- ]dependent\b",
    r"\bnon[- ]english\b",
    r"\bmonolingual\b",
    r"\bbilingual\b",
    r"\bmultilingual\b",
    r"\bcross[- ]?lingual\b",
    r"\bcross[- ]language\b",
    r"\blanguage pair(?:s)?\b",
    r"\btarget language\b",
    r"\bsource language\b",
    r"\bforeign language\b",
    r"\bspecific language\b",
    r"\bparticular language\b",
    r"\bsingle[- ]language\b",
    r"\bone[- ]language\b",
    r"\benglish[- ]only\b",
)
_AAN_LANG_RX = re.compile("|".join(_AAN_LANGUAGE_SCOPE_LINES), re.I)
_AAN_GENERAL_LINES = (
    r"\blanguage[- ]independent\b",
    r"\blanguage[- ]general\b",
    r"\blanguage[- ]agnostic\b",
    r"\benglish[- ]only\b",
    r"\bmonolingual english\b",
    r"\bsingle language model\b",
    r"\bgeneral[- ]purpose\b",
    r"\blanguage neutral\b",
    r"\bdomain[- ]independent\b",
    r"\blanguage universal\b",
    r"\bany language\b",
    r"\ball languages\b",
    r"\bmultilingual method\b",
    r"\blanguage[- ]specific method\b",
    r"\bnot language[- ]specific\b",
    r"\bno specific language\b",
    r"\bregardless of language\b",
    r"\blanguage[- ]free\b",
)
_AAN_GENERAL_RX = re.compile("|".join(_AAN_GENERAL_LINES), re.I)

# ---------------------------------------------------------------------------
# DB2 (real_prose_multitable): entailment vs contradiction on (context, claim).
# 20 lines of contradiction / entailment lexical cues.
# ---------------------------------------------------------------------------
_CONTRADICTION_LINES = (
    r"\b(?:not|n't|no|never|none|nobody|nothing|neither|nor|without|cannot)\b",
    r"\b(?:isn't|aren't|wasn't|weren't|doesn't|don't|didn't|hasn't|haven't|hadn't|won't|wouldn't|can't|couldn't|shouldn't)\b",
    r"\b(?:fail|fails|failed|failing|failure)\b",
    r"\b(?:impossible|unable|unavailable|incorrect|false|wrong|invalid|untrue)\b",
    r"\b(?:refuse|refuses|refused|deny|denies|denied|reject|rejects|rejected)\b",
    r"\b(?:contrary|contradict|contradicts|contradicted|contradiction|opposite|opposed|opposing)\b",
    r"\b(?:unlike|instead|rather than|in contrast|on the contrary|whereas|however|but not)\b",
    r"\b(?:lack|lacks|lacked|lacking|missing|absent|void|devoid)\b",
    r"\b(?:stop|stops|stopped|prevent|prevents|prevented|avoid|avoids|avoided|prohibit|prohibits)\b",
    r"\b(?:less than|more than|at most|at least|fewer than|greater than|no more than|no less than)\b",
    r"\b(?:only if|only when|unless|except|excluding|other than|other than that)\b",
    r"\b(?:different from|differs from|differ from|changed from|shifted from)\b",
    r"\b(?:decrease|decreased|decline|declined|drop|dropped|reduce|reduced|lower|lowered)\b",
    r"\b(?:increase|increased|rise|rose|higher|greater|more)\b",
    r"\b(?:before|after|prior to|subsequent to|early|late)\b",
    r"\b(?:never again|no longer|out of|away from|off of|reverse|reversed)\b",
    r"\b(?:disagree|disagrees|disagreed|disapprove|disapproves|criticize|criticizes)\b",
    r"\b(?:improbable|doubtful|unlikely|uncertain|unsupported|unfounded)\b",
    r"\b(?:all|every|always|everyone|everything)\b",
    r"\b(?:only|solely|exclusively|merely|just)\b",
)
_CONTRADICTION_RX = re.compile("|".join(_CONTRADICTION_LINES), re.I)
_ENTAILMENT_LINES = (
    r"\b(?:yes|indeed|supported|supports|confirm|confirms|confirmed|consistent)\b",
    r"\b(?:therefore|thus|hence|so that|because|since|as a result|consequently)\b",
    r"\b(?:same|identical|equal|equivalent|matches|matching|aligned|agrees)\b",
    r"\b(?:also|both|too|as well|additionally|furthermore|moreover)\b",
    r"\b(?:includes|including|contains|containing|consists of|comprises)\b",
    r"\b(?:shows that|demonstrates that|indicates that|suggests that|means that)\b",
    r"\b(?:known as|called|named|defined as|described as|referred to as)\b",
    r"\b(?:can|possible|able|capable|allows|enables|permits)\b",
)
_ENTAILMENT_RX = re.compile("|".join(_ENTAILMENT_LINES), re.I)

# ---------------------------------------------------------------------------
# DB1 (real_prose_fever): domain-hardened fact-verification cues.
# Lexical-overlap ratio + negation mismatch + numeric/date mismatch +
# antonym-change/relation gazetteer rules.
# ---------------------------------------------------------------------------
_FEVER_NEG_LINES = (
    r"\b(?:not|n't|no|never|cannot|can't|doesn't|don't|didn't|isn't|aren't|"
    r"wasn't|weren't|won't|wouldn't|shouldn't|couldn't|without|unlikely|"
    r"false|untrue|incorrect|denied|reject(?:ed|s)?|lack(?:s|ed)?|unable|"
    r"none|neither|nor|except|fail(?:s|ed)?)\b",
)
_FEVER_NEG_RX = re.compile("|".join(_FEVER_NEG_LINES), re.I)
_FEVER_NUM_RX = re.compile(r"\b\d[\d,.]*\b")
_FEVER_ANTONYM_GAZ = re.compile(
    r"\b(?:increase[ds]?|decrease[ds]?|higher|lower|more|less|fewer|"
    r"before|after|north|south|east|west|first|last|old|new|older|younger|"
    r"won|lost|win|lose|alive|dead|open|closed|largest|smallest|biggest|"
    r"longest|shortest|early|late|former|later|above|below|major|minor|"
    r"majority|minority|include|exclude|including|excluding|always|never|"
    r"only|all|none)\b", re.I)
_FEVER_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "by",
    "with", "from", "as", "at", "is", "are", "was", "were", "be", "been",
    "being", "do", "does", "did", "can", "could", "would", "should", "will",
    "shall", "may", "might", "must", "have", "has", "had", "this", "that",
    "these", "those", "it", "its", "their", "they", "them", "he", "she",
    "we", "you", "i", "which", "what", "who", "when", "where", "why", "how",
}


# ---------------------------------------------------------------------------
# DB1 (aan_1) Round-4 comprehensive world-language / NLP-domain gazetteer.
# ---------------------------------------------------------------------------
_GAZ_LANGS = set("""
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
sanskrit pali avestan sumerian akkadian egyptian coptic gothic latin
bantu slavic romance germanic indo-european uralic turkic semitic dravidian austronesian austroasiatic
sino-tibetan tai-kadai niger-congo afro-asiatic koreanic japonic mongolic tungusic eskimo-aleut
na-dene algonquian siouan uto-aztecan mayan iroquoian creole pidgin
chichewa kinyarwanda kirundi luganda umbundu kimbundu lingala tigrinya afar sidamo
maltese luxembourgish faroese udmurt mari mordvin komi khanty mansia
haitian balinese bugis acehnese minangkabau mapudungun
""".split())
_GAZ_PHRASES = (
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
    "afro-asiatic languages", "indo-european languages", "low-resource language",
    "low resource language", "resource-scarce language", "endangered language",
    "under-resourced language", "less-resourced language",
)
_GAZ_EXCLUDE = (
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
_GAZ_LANG_RX = re.compile(
    r"(?<![a-z])(?:" + "|".join(
        sorted(set(_GAZ_LANGS), key=len, reverse=True) + list(_GAZ_PHRASES))
    + r")(?![a-z])", re.I)


def _gazetteer_lang_specific(text: str) -> bool:
    low = " " + " ".join(str(text or "").lower().split()) + " "
    for ex in _GAZ_EXCLUDE:
        if (" " + ex + " ") in low:
            return False
    return bool(_GAZ_LANG_RX.search(str(text or "")))


def _claim_spans(text: str) -> tuple:
    s = str(text or "")
    ai = s.find("Claim A:")
    bi = s.find("Claim B:")
    if ai >= 0 and bi > ai:
        return s[ai + len("Claim A:"):bi], s[bi + len("Claim B:"):]
    return s, s


def _fever_tokens(text: str) -> list:
    out, buf = [], []
    for ch in str(text).lower():
        if ch.isalnum():
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))
    return out


def _fever_split(text: str) -> tuple:
    s = str(text or "")
    i = s.find("Claim:")
    if i >= 0 and s.startswith("Evidence:"):
        return s[len("Evidence:"):i].strip(), s[i + len("Claim:"):].strip()
    if i >= 0:
        return s[:i].strip(), s[i + len("Claim:"):].strip()
    return s, ""


def _fever_predict(row: Dict[str, Any]) -> str:
    text = str(row.get("text", "") or "")
    ev, cl = _fever_split(text)
    ev_toks = [w for w in _fever_tokens(ev)
               if w not in _FEVER_STOP and not w.isdigit()]
    cl_toks = [w for w in _fever_tokens(cl)
               if w not in _FEVER_STOP and not w.isdigit()]
    es, cs = set(ev_toks), set(cl_toks)
    ratio = len(es & cs) / float(max(1, len(cs)))
    nums_e = set(_FEVER_NUM_RX.findall(ev.lower()))
    nums_c = set(_FEVER_NUM_RX.findall(cl.lower()))
    num_mis = bool(nums_c) and bool(nums_e) and not (nums_c & nums_e)
    neg_mis = bool(_FEVER_NEG_RX.search(ev)) != bool(
        _FEVER_NEG_RX.search(cl))
    ce = set(w.lower() for w in _FEVER_ANTONYM_GAZ.findall(cl.lower()))
    ee = set(w.lower() for w in _FEVER_ANTONYM_GAZ.findall(ev.lower()))
    ant_mis = bool(ce) and bool(ee) and not (ce & ee)
    if num_mis or neg_mis or ant_mis or ratio < 0.35:
        return "refutes"
    return "supports"


def _text(row: Dict[str, Any]) -> str:
    return " ".join(str(row.get(k, "") or "") for k in
                    ("text", "text2", "detail_text"))


def predict_theme(db_key: str, row: Dict[str, Any]) -> str:
    """Predict semantic theme from prompt-visible row fields only."""
    text = _text(row)
    if db_key == "aan_1":
        if _AAN_GENERAL_RX.search(text) and not _AAN_LANG_RX.search(text):
            return "general"
        if _AAN_LANG_RX.search(text):
            return "lang_specific"
        return "lang_specific" if _gazetteer_lang_specific(text) else "general"
    if db_key == "real_prose_multitable":
        c = len(_CONTRADICTION_RX.findall(text))
        e = len(_ENTAILMENT_RX.findall(text))
        return "contradict" if c > e else "entail"
    if db_key == "real_prose_fever":
        return _fever_predict(row)
    if db_key == "real_prose_contrast":
        claim_a, claim_b = _claim_spans(text)
        def _score(s: str) -> int:
            return (len(_ENTAILMENT_RX.findall(s)) -
                    len(_CONTRADICTION_RX.findall(s)))
        return "claim_a" if _score(claim_a) >= _score(claim_b) else "claim_b"
    # deterministic synthetic fallback (CPU smoke only)
    return "class_a" if (len(text) % 2 == 0) else "class_b"


def predict_themes(db_key: str, rows: Sequence[Dict[str, Any]]) -> list:
    return [predict_theme(db_key, r) for r in rows]
