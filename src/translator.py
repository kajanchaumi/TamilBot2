"""
Overview

Detect language → Tamil / Tanglish / English
Convert queries → English or Tamil (for search & LLM)
Translate final answer → Tamil



"""
#Used to track what the system is doing internally.
import logging 

#Used for Regular Expressions (pattern matching)
import re 

#Used for type hinting
from typing import List

#Used for translation
from deep_translator import GoogleTranslator

#Creates a logger object for this file/module.
logger = logging.getLogger(__name__)

#Detect if text contains Tamil characters
_TAMIL_SCRIPT_RE = re.compile(r"[\u0B80-\u0BFF]")

# Limit size of text sent to translation API
# Why 3500?
# GoogleTranslator limit ≈ 5000 characters, but we use a smaller chunk size to be safe and allow for some overhead.
_TRANSLATE_CHUNK = 3_500


#Tanglish Detection


_TANGLISH_SIGNALS: frozenset = frozenset([


    # ── Pronouns & demonstratives ────────────────────────────────
    "naan", "nee", "avan", "aval", "avanga", "naanga", "ungalukku",
    "enakku", "avanukkku", "avalukku", "idhu", "adhu", "intha",
    "antha", "ivanga", "avanga", "ithu", "athu", "ithoda", "athoda",


    # ── Question words ───────────────────────────────────────────
    "enna", "yenna", "ethu", "yethu", "epdi", "yepdi", "eppadi",
    "yeppadi", "enga", "yenge", "engey", "evlo", "evvalavu",
    "yaaru", "yaar", "yen", "yen", "eppo", "yeppo",


    # ── Common adverbs / adjectives ──────────────────────────────
    "konjam", "romba", "mikka", "periya", "chinna", "nalla",
    "ketta", "pudusu", "pazhaiya", "mukkiyam", "sariya",
    "thappu", "correct", "seri", "okay", "okva",


    # ── Affirmations / negations ─────────────────────────────────
    "aam", "aama", "illa", "illai", "vendam", "venda",
    "theriyum", "theriyala", "theriyuma", "theriyada",
    "puriyum", "puriyala", "mudiyum", "mudiyala", "mudiyada",


    # ── Verbs (base / past / future / imperative forms) ─────────
    "sollu", "sollunga", "sollungal", "sollen", "solluvom",
    "pannu", "panni", "pannunga", "pannuvom", "pannida",
    "paaru", "paarungal", "paaruda", "paarthen", "paarunga",
    "kelu", "kelunga", "keluda", "ketpen",
    "vaa", "vaanga", "va", "vandhan", "vanthal",
    "po", "poda", "ponga", "poyitten", "poven",
    "seiyal", "seiyanum", "seiyungal", "seiyada",
    "vechu", "vechurkka", "vechirukka",
    "podu", "poduvom", "pottukko",
    "edhu", "edunga", "edukanum",
    "thaa", "thaanga", "tharuvom",
    "paarkkanum", "pathukanum", "pathungal",
    "mudichu", "mudichuko", "mudikaala",
    "irukku", "irukkenu", "irunda", "irundha",
    "agum", "aagum", "aanum",
    "mudiyuma", "mudiyuma", "pudikuma",


    # ── Postpositions / conjunctions ─────────────────────────────
    "la", "le", "kita", "kitta", "oda", "odu",
    "pakkam", "mela", "keela", "ndunga",
    "aana", "aana", "aaga", "aagave",
    "nu", "nnu", "nnu", "dhaan", "than",
    "ellam", "yellam", "maatom", "maatom",


    # ── Time words ───────────────────────────────────────────────
    "inniku", "naalaikku", "nethu", "munaadi",
    "ippo", "appuram", "mudila",


    # ── Common Tanglish cyber / social words ─────────────────────
    "share", "pannathey", "click", "pannida", "link",
    "message", "anuppu", "block", "report", "pannunga",
    "account", "hack", "pannivitanga", "password", "maaththu",
    "otp", "sollathey", "scam", "message", "varudhu",


    # ── Common filler / discourse words ─────────────────────────
    "da", "di", "bro", "machi", "dei", "dei",
    "aprom", "appuram", "sari", "ingey", "angey",
    "ivlo", "avlo",
])




# ─────────────────────────────────────────────────────────────────
# Signal B – Tamil suffix patterns in Roman script
#
# Real Tanglish words almost always end with one of these suffixes.
# Examples:  pannunga, seiyanum, irukku, vandhutten, mudikaala


#limitations
# False positives possible:
# "formula" → ends with "la"


# ─────────────────────────────────────────────────────────────────


_TANGLISH_SUFFIX_RE = re.compile(
    r"\b\w{2,}"          # at least 2-char stem
    r"(?:"
    r"ukku|uku"          # dative  e.g. "enakku", "ithukku"
    r"|inga|unga|nga"    # imperative plural / polite
    r"|anum|aanum"       # necessity  e.g. "seiyanum"
    r"|iren|uiren"       # present tense first person
    r"|tten|itten"       # past tense first person
    r"|vom|uvom"         # future tense first person plural
    r"|aal|ala"          # conditional / negation suffix
    r"|kku\b"            # dative shortform
    r"|la\b"             # locative  e.g. "Facebook la"
    r"|nu\b|nnu\b"       # quotative  e.g. "sollu nu"
    r"|oda\b|odu\b"      # comitative  e.g. "en kita oda"
    r"|um\b"             # inclusive suffix  e.g. "nanum"
    r"|da\b|di\b"        # informal vocative
    r")\b",
    re.IGNORECASE,
)




# ─────────────────────────────────────────────────────────────────
# Signal C – Tamil verb-stem patterns in Roman
#
# Matches the most frequent Tamil verb stems + common inflections.


# Limitation


# May miss:
# Rare verbs
# Misspellings
# ─────────────────────────────────────────────────────────────────


_TANGLISH_VERB_RE = re.compile(
    r"\b(?:"
    r"pann\w*"           # pannu / panni / pannunga / pannivitanga …
    r"|seiy\w*"          # seiyanum / seiyungal …
    r"|sollu\w*|soll\w+" # sollu / solluvom …
    r"|paaru\w*|paar\w+" # paaru / paarungal …
    r"|poidu\w*|poid\w+" # poiduven / poiduchu …
    r"|vandh\w*|vanth\w*"# vandhutten / vanthal …
    r"|irukk\w*"         # irukku / irukkenu …
    r"|mudiyu\w*"        # mudiyuma / mudiyada …
    r"|theriy\w*"        # theriyuma / theriyala …
    r"|edunga\w*|edukk\w*" # edunga / edukanum …
    r"|pathung\w*|pathu\w+" # pathungal …
    r"|agum\w*|aagum\w*" # agum / aagum …
    r")\b",
    re.IGNORECASE,
)


# Language detection

"""
The language detection function first checks for Tamil Unicode characters to identify native Tamil script queries. If Tamil script is not detected, the system applies a hybrid Tanglish detection mechanism using three signals: lexical matches against a curated Tanglish word list, morphological suffix patterns, and verb-stem patterns. A voting strategy is then used, where at least two active signals are required to classify the input as Tanglish. Inputs that do not satisfy these conditions are classified as English.
"""


def detect_language(text: str) -> str:
    """
    Classify the user's query as Tamil script, Tanglish, or English.

    Algorithm
    ─────────
    1. If any Tamil Unicode character (U+0B80–U+0BFF) is present
       → return "ta" immediately.

    2. Three independent Tanglish signals vote:
         A) At least 1 token matches the large signal-word set
         B) At least 1 word ends with a Tamil Roman suffix
         C) At least 1 word matches a Tamil verb-stem pattern

       If 2 or more signals fire → return "tanglish".
       (Requiring 2 avoids false positives on English words
        that happen to match a single short suffix like "-la".)

    3. Otherwise → return "en".

    Returns
    -------
    "ta"       – Tamil script
    "tanglish" – Tamil written in Roman letters
    "en"       – English
    """
    # ── Signal 0: Tamil Unicode ──────────────────────────────────
    if _TAMIL_SCRIPT_RE.search(text):
        logger.debug("[Translator] detect_language → ta (Tamil script found)")
        return "ta"

    lower = text.lower()
    tokens = set(lower.split())

    # ── Signal A: signal-word match ──────────────────────────────
    sig_a = bool(tokens & _TANGLISH_SIGNALS)

    # ── Signal B: Tamil suffix pattern ───────────────────────────
    sig_b = bool(_TANGLISH_SUFFIX_RE.search(lower))

    # ── Signal C: Tamil verb-stem pattern ────────────────────────
    sig_c = bool(_TANGLISH_VERB_RE.search(lower))

    votes = sum([sig_a, sig_b, sig_c])
    logger.debug(
        "[Translator] detect_language | sigA=%s sigB=%s sigC=%s votes=%d",
        sig_a, sig_b, sig_c, votes,
    )

    if votes >= 2:
        logger.info("[Translator] detect_language → tanglish (votes=%d)", votes)
        return "tanglish"

    logger.debug("[Translator] detect_language → en")
    return "en"



# Query translation for vector search

def translate_to_english(text: str, source_lang: str = "auto") -> str:
    """
    Translate user query to English.

    Used to produce the English version of the question that is
    injected into the English-language LLM prompt (Step 6 of
    the updated pipeline).

    Returns the original text unchanged if source_lang is already
    "en", or if translation fails (safe fallback).
    """
    if source_lang == "en":
        logger.debug("[Translator] translate_to_english – already English.")
        return text

    try:
        translated = GoogleTranslator(source="auto", target="en").translate(text)
        if not translated or translated.strip() == text.strip():
            logger.warning("[Translator] translate_to_english – result identical to input.")
            return text
        logger.info(
            "[Translator] EN ← %s  |  '%s' → '%s'",
            source_lang, text[:50], translated[:50],
        )
        return translated
    except Exception as exc:
        logger.warning("[Translator] translate_to_english failed (%s) – returning original.", exc)
        return text


def get_search_query(text: str, detected_lang: str) -> str:
    """
    Return the optimal query string for Pinecone vector search.

    Strategy (multilingual hybrid):
      • Tamil script  → use as-is  (multilingual-e5-large handles Tamil natively)
      • English       → use as-is
      • Tanglish      → translate to Tamil before embedding
                        (produces a cleaner embedding than mixed Roman/Tamil)

    Falls back to the original text if translation fails.
    """
    if detected_lang in ("en", "ta"):
        return text   # no translation needed

    # Tanglish → Tamil for better Pinecone embedding quality
    try:
        tamil_version = GoogleTranslator(source="auto", target="ta").translate(text)
        if tamil_version and tamil_version.strip() != text.strip():
            logger.info(
                "[Translator] Tanglish → Tamil for search: '%s' → '%s'",
                text[:40], tamil_version[:40],
            )
            return tamil_version
    except Exception as exc:
        logger.warning("[Translator] Tanglish→Tamil for search failed (%s) – using original.", exc)

    return text


# ─────────────────────────────────────────────────────────────────
# Answer translation  (NEW in v2)
# ─────────────────────────────────────────────────────────────────

def translate_answer_to_tamil(english_answer: str) -> str:
    """
    Translate the LLM's English answer to Tamil.

    This is the final translation step in the updated pipeline.
    The LLM generates its answer in English; this function converts
    the complete answer to Tamil for the user.

    Handles long answers by splitting at sentence boundaries so
    each chunk stays within GoogleTranslator's ~4 000-char limit.
    Chunks are translated independently and concatenated.

    Returns the original English answer unchanged on total failure
    (so the user always receives some response).
    """
    if not english_answer or not english_answer.strip():
        return english_answer

    # Skip translation if the answer is already in Tamil
    if _TAMIL_SCRIPT_RE.search(english_answer[:100]):
        logger.debug("[Translator] translate_answer_to_tamil – already Tamil.")
        return english_answer

    # ── Split into safe chunks at sentence boundaries ────────────
    chunks = _split_into_chunks(english_answer, _TRANSLATE_CHUNK)
    translated_chunks: List[str] = []

    for i, chunk in enumerate(chunks):
        if not chunk.strip():
            translated_chunks.append(chunk)
            continue
        try:
            result = GoogleTranslator(source="en", target="ta").translate(chunk)
            if result and result.strip():
                translated_chunks.append(result)
                logger.debug("[Translator] Chunk %d/%d translated.", i + 1, len(chunks))
            else:
                logger.warning("[Translator] Chunk %d returned empty – keeping original.", i + 1)
                translated_chunks.append(chunk)
        except Exception as exc:
            logger.warning(
                "[Translator] Chunk %d translation failed (%s) – keeping original.", i + 1, exc
            )
            translated_chunks.append(chunk)

    tamil_answer = " ".join(translated_chunks)
    logger.info(
        "[Translator] Answer translated to Tamil (%d → %d chars).",
        len(english_answer), len(tamil_answer),
    )
    return tamil_answer


# ─────────────────────────────────────────────────────────────────
# translate_to_tamil — kept for get_search_query compatibility
# ─────────────────────────────────────────────────────────────────

def translate_to_tamil(text: str) -> str:
    """
    Translate arbitrary text to Tamil script.

    Retained for backward compatibility (used by get_search_query
    for Tanglish → Tamil conversion before Pinecone embedding).
    For translating the LLM answer use translate_answer_to_tamil().
    """
    try:
        translated = GoogleTranslator(source="auto", target="ta").translate(text)
        logger.debug("[Translator] → Tamil: '%s'", (translated or "")[:40])
        return translated if translated else text
    except Exception as exc:
        logger.warning("[Translator] translate_to_tamil failed (%s) – returning original.", exc)
        return text


# ─────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────
# Multi-language answer translation  (Change 2 – language toggle)
# ─────────────────────────────────────────────────────────────────

# Maps UI language codes to GoogleTranslator target codes.
# "tan" (Tanglish) and "sin" (Singlish) are romanised scripts that
# Google Translate cannot produce as a *target*; we return the
# English answer unchanged so the user still gets a readable reply.
_LANG_TO_GT: dict = {
    "ta" : "ta",   # Tamil script
    "si" : "si",   # Sinhala script
    "en" : None,   # English — no translation needed
    "tan": None,   # Tanglish — return English (cannot auto-generate)
    "sin": None,   # Singlish — return English (cannot auto-generate)
}

_LANG_DISPLAY: dict = {
    "ta" : "Tamil",
    "si" : "Sinhala",
    "en" : "English",
    "tan": "Tanglish",
    "sin": "Singlish",
}


def translate_answer_to_language(english_answer: str, target_lang: str = "ta") -> str:
    """
    Translate the LLM's English answer to the user-selected language.

    Parameters
    ----------
    english_answer : Plain English answer from the LLM.
    target_lang    : One of  "ta" | "si" | "en" | "tan" | "sin"
                     Defaults to "ta" (Tamil) for backward compatibility.

    Returns
    -------
    Translated string, or the original English on failure / unsupported target.
    """
    if not english_answer or not english_answer.strip():
        return english_answer

    # Normalise code
    lang_code = target_lang.lower().strip() if target_lang else "ta"
    gt_target = _LANG_TO_GT.get(lang_code)

    # English / Tanglish / Singlish → return English as-is
    if gt_target is None:
        logger.debug(
            "[Translator] translate_answer_to_language – lang=%s, returning English.",
            lang_code,
        )
        return english_answer

    # Already in the target script? Skip.
    if lang_code == "ta" and _TAMIL_SCRIPT_RE.search(english_answer[:100]):
        logger.debug("[Translator] translate_answer_to_language – already Tamil.")
        return english_answer

    # Split into safe chunks and translate
    chunks = _split_into_chunks(english_answer, _TRANSLATE_CHUNK)
    translated_chunks: List[str] = []

    for i, chunk in enumerate(chunks):
        if not chunk.strip():
            translated_chunks.append(chunk)
            continue
        try:
            result = GoogleTranslator(source="en", target=gt_target).translate(chunk)
            if result and result.strip():
                translated_chunks.append(result)
                logger.debug(
                    "[Translator] %s chunk %d/%d translated.",
                    _LANG_DISPLAY[lang_code], i + 1, len(chunks),
                )
            else:
                translated_chunks.append(chunk)
        except Exception as exc:
            logger.warning(
                "[Translator] %s chunk %d translation failed (%s) – keeping English.",
                _LANG_DISPLAY.get(lang_code, lang_code), i + 1, exc,
            )
            translated_chunks.append(chunk)

    translated = " ".join(translated_chunks)
    logger.info(
        "[Translator] Answer translated to %s (%d → %d chars).",
        _LANG_DISPLAY.get(lang_code, lang_code),
        len(english_answer), len(translated),
    )
    return translated


def _split_into_chunks(text: str, max_chars: int) -> List[str]:
    """
    Split text into chunks of at most max_chars characters,
    preferring to break at sentence-ending punctuation (. ! ? \\n)
    to keep translated sentences coherent.
    """
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    # Split on sentence boundaries; keep the delimiter attached
    sentences = re.split(r"(?<=[.!?\n])\s+", text)
    current   = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= max_chars:
            current = (current + " " + sentence).lstrip()
        else:
            if current:
                chunks.append(current.strip())
            # If a single sentence is larger than the limit, hard-split it
            if len(sentence) > max_chars:
                for i in range(0, len(sentence), max_chars):
                    chunks.append(sentence[i : i + max_chars])
                current = ""
            else:
                current = sentence

    if current.strip():
        chunks.append(current.strip())

    return chunks