"""
pipeline.py

  STEP 0   Small-talk fast path (NEW)
             → Greetings / farewells / thanks handled instantly
             → NO translation, NO Pinecone, NO LLM call

  STEP 1   User Query received
  STEP 2   Language Detection
  STEP 3   Translate to English (for LLM prompt)

  STEP 4   Safety Check (2-tier: keyword -> LLM)
             FAIL -> return safe message and STOP

  STEP 5   Domain Check (2-tier: keyword -> LLM)
             FAIL -> return polite fallback and STOP

  STEP 6  PARALLEL Processing:
             6a) Pinecone Multi-Namespace Retrieval
                 -> Top-K from each namespace
                 -> Merge and de-duplicate
             6b) Query Categorization (LLM)
                 -> For guided solution routing

  STEP 7   Build Prompt (English question + context + history)

  STEP 8   Call LLM -> Generate English Answer

  STEP 9  Guided Solution Generation
             -> If category matched: generate structured steps
             -> Else: skip

  STEP 10  Translate to target language
             (ta / si / en / tan / sin)

  STEP 10b Tamil TTS Audio Generation (NEW)
             -> Convert translated answer to .mp3
             -> Non-blocking: falls back to text-only on failure

  STEP 11 Format response (HTML + sources) and persist to memory

"""

import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError
from typing import Any, Dict, List, Optional

from config import MAX_CONTEXT_TOKENS
from src.formatter import build_response
from src.memory import ChatMemory
from src.prompts import (
    FINAL_ANSWER_PROMPT,
    GUIDED_CLASSIFIER_PROMPT,
    GUIDED_SOLUTION_PROMPT,
    GUIDED_CATEGORY_KEYS,
    REFUSALS,
)
from src.safety import domain_check, safety_check
from src.translator import (
    detect_language,
    get_search_query,
    translate_answer_to_language,
    translate_answer_to_tamil,
    translate_to_english,
)

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 4

# Toggle: set False to suppress printing the full prompt (saves terminal space)
_PRINT_FULL_PROMPT = True


# =============================================================================
# ADDED: Small-talk detection tables
#   Keys   = normalised user phrases (lowercase, no punctuation)
#   Values = response category key looked up in _SMALL_TALK_RESPONSES
# =============================================================================

_SMALL_TALK_RESPONSES: dict = {
    "greeting": (
        "வணக்கம்! 🛡️ நான் <strong>சைபர் காவலன்</strong>. "
        "இணைய பாதுகாப்பு (Cyber Safety) பற்றி உங்களுக்கு என்ன உதவி வேண்டும்?"
    ),
    "farewell": (
        "நன்றி! மீண்டும் சந்திப்போம்! 👋 "
        "இணையத்தில் பாதுகாப்பாக இருங்கள்! 🛡️"
    ),
    "thanks": (
        "நன்றி! உங்களுக்கு உதவியது மகிழ்ச்சி! 😊 "
        "வேறு ஏதாவது இணைய பாதுகாப்பு கேள்வி இருந்தால் கேளுங்கள்."
    ),
    "status": (
        "நான் நலமாக இருக்கிறேன்! 😊 "
        "இணைய பாதுகாப்பு (Cyber Safety) பற்றி ஏதாவது கேட்கலாம்! 🛡️"
    ),
    "ok": (
        "சரி! 👍 வேறு ஏதாவது கேள்வி இருந்தால் கேளுங்கள்."
    ),
}

_SMALL_TALK_MAP: dict = {
    # Greetings
    "hi": "greeting", "hello": "greeting", "hey": "greeting",
    "hii": "greeting", "hiii": "greeting", "hai": "greeting",
    "helo": "greeting", "helo there": "greeting",
    "greetings": "greeting", "howdy": "greeting",
    "good morning": "greeting", "good afternoon": "greeting",
    "good evening": "greeting", "good day": "greeting",
    "hi there": "greeting", "hello there": "greeting",
    "hey there": "greeting", "morning": "greeting",
    "vanakkam": "greeting", "vannakam": "greeting",
    "namaste": "greeting", "namasthe": "greeting",
    "namaskar": "greeting",
    "வணக்கம்": "greeting", "வணக்கங்கள்": "greeting",
    # Farewells
    "bye": "farewell", "goodbye": "farewell", "good bye": "farewell",
    "see you": "farewell", "see ya": "farewell", "cya": "farewell",
    "good night": "farewell", "take care": "farewell",
    "farewell": "farewell", "ttyl": "farewell", "later": "farewell",
    "gotta go": "farewell", "tata": "farewell",
    "பை": "farewell", "நன்றி பை": "farewell", "விடைபெறுகிறேன்": "farewell",
    # Thanks / Positive
    "thanks": "thanks", "thank you": "thanks", "thank u": "thanks",
    "thx": "thanks", "ty": "thanks", "thnx": "thanks", "thnks": "thanks",
    "thankyou": "thanks", "many thanks": "thanks",
    "thanks a lot": "thanks", "thank you so much": "thanks",
    "appreciate it": "thanks", "appreciated": "thanks",
    "awesome": "thanks", "great": "thanks", "wonderful": "thanks",
    "excellent": "thanks", "perfect": "thanks", "nice": "thanks",
    "cool": "thanks", "super": "thanks", "brilliant": "thanks",
    "amazing": "thanks", "fantastic": "thanks", "helpful": "thanks",
    "நன்றி": "thanks", "மிக்க நன்றி": "thanks", "மிகவும் நன்றி": "thanks",
    "nandri": "thanks", "romba nandri": "thanks",
    # Status
    "how are you": "status", "how r u": "status", "how are u": "status",
    "how are you doing": "status", "how do you do": "status",
    "what's up": "status", "whats up": "status", "wassup": "status",
    "sup": "status", "how's it going": "status", "hows it going": "status",
    "நீங்கள் எப்படி இருக்கிறீர்கள்": "status",
    "நீங்கள் நலமா": "status",
    # OK / Acknowledgement
    "ok": "ok", "okay": "ok", "alright": "ok", "got it": "ok",
    "understood": "ok", "noted": "ok", "sure": "ok", "fine": "ok",
    "i see": "ok", "makes sense": "ok", "i understand": "ok",
    "sounds good": "ok", "ok thanks": "ok", "okay thanks": "ok",
    "சரி": "ok", "ஓகே": "ok", "புரிகிறது": "ok",
}


def detect_small_talk(query: str) -> Optional[str]:
    """
    ADDED: Detect if the user query is PURELY a small-talk phrase.

    Returns a predefined Tamil HTML response string if matched,
    or None if the query must go through the full pipeline.

    Rules
    -----
    - Case-insensitive, punctuation-stripped matching
    - Only fires when the entire query (<=5 words) consists of
      known small-talk words (never for mixed queries)
    - Does NOT call translation, Pinecone, or LLM
    """
    cleaned = re.sub(r"[!?.,'\"*]+", "", query.strip().lower()).strip()
    if not cleaned:
        return None

    # 1. Direct full-phrase match
    if cleaned in _SMALL_TALK_MAP:
        category = _SMALL_TALK_MAP[cleaned]
        logger.info("[Pipeline] Small-talk detected (direct): '%s' -> %s", cleaned, category)
        return _SMALL_TALK_RESPONSES[category]

    # 2. Short query (<=5 words): ALL tokens must be recognised small-talk words
    tokens = cleaned.split()
    if 1 <= len(tokens) <= 5:
        categories = [_SMALL_TALK_MAP.get(tok) for tok in tokens]
        if all(c is not None for c in categories):
            category = categories[0]
            logger.info(
                "[Pipeline] Small-talk detected (token): '%s' -> %s", cleaned, category
            )
            return _SMALL_TALK_RESPONSES[category]

    return None


# =============================================================================
# ADDED: Tamil Text-to-Speech (gTTS - free, no API key required)
# =============================================================================

# Maps pipeline language codes to gTTS language codes
_TTS_LANG_MAP: dict = {
    "ta"      : "ta",   # Tamil       - well supported by gTTS
    "si"      : "si",   # Sinhala     - supported by gTTS
    "en"      : "en",   # English
    "tan"     : "en",   # Tanglish -> speak English (no Romanised Tamil TTS)
    "sin"     : "en",   # Singlish -> speak English
}


def _generate_tts_audio(text: str, target_lang: str = "ta") -> Optional[str]:
    """
    ADDED: Convert text to speech using gTTS, returned as a base64 data URL.

    No files are written to disk. The returned string is a data: URI that
    the browser plays directly in <audio> and downloads via the download
    attribute on an <a> tag — no static folder or server route needed.

    Parameters
    ----------
    text        : The translated answer (HTML tags are stripped automatically).
    target_lang : Pipeline language code ("ta", "si", "en", "tan", "sin").

    Returns
    -------
    "data:audio/mpeg;base64,<...>" string, or None on any failure.

    Notes
    -----
    - gTTS is free and requires no API key.
    - HTML tags are stripped before synthesis.
    - Audio is capped at 3000 characters to stay within gTTS limits.
    - Install with: pip install gTTS
    """
    try:
        import base64
        from io import BytesIO
        from gtts import gTTS  # lazy import to avoid startup cost

        lang_code = _TTS_LANG_MAP.get(target_lang, "ta")

        # Strip HTML tags and normalise whitespace
        clean = re.sub(r"<[^>]+>", " ", text)
        clean = re.sub(r"&[a-z]+;", " ", clean)
        clean = re.sub(r"\s+", " ", clean).strip()

        if not clean:
            logger.warning("[TTS] Empty text after HTML stripping - skipping.")
            return None

        # Cap at 3000 chars to respect gTTS internal limits
        clean = clean[:3_000]

        # Generate audio entirely in memory — nothing written to disk
        buf = BytesIO()
        tts = gTTS(text=clean, lang=lang_code, slow=False)
        tts.write_to_fp(buf)
        buf.seek(0)

        # Encode as base64 data URL
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        logger.info("[TTS] Audio generated in memory (lang=%s, %d chars)", lang_code, len(clean))
        return f"data:audio/mpeg;base64,{b64}"

    except ImportError:
        logger.error("[TTS] gTTS not installed. Run: pip install gTTS")
        return None
    except Exception as exc:
        logger.warning("[TTS] Audio generation failed (%s) - text-only fallback.", exc)
        return None


# =============================================================================
# Helpers
# =============================================================================

def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // _CHARS_PER_TOKEN)


def _step(n: int, msg: str, *args) -> None:
    """Print a clearly labelled pipeline step to stdout AND logger."""
    formatted = f"\n{'='*60}\n[STEP {n}] {msg % args if args else msg}\n{'='*60}"
    print(formatted, flush=True)
    logger.info("[STEP %d] %s", n, msg % args if args else msg)


def _sub(label: str, value: str, indent: int = 4) -> None:
    """Print an indented sub-item under a step."""
    pad = " " * indent
    print(f"{pad}{label}: {value}", flush=True)


class RAGPipeline:
    """
    Stateful RAG pipeline with full terminal step logging.

    One shared instance lives in app.py; per-request isolation is
    achieved by swapping the ChatMemory reference before each run().
    """

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        memory: Optional[ChatMemory] = None,
        print_full_prompt: bool = _PRINT_FULL_PROMPT,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.memory = memory or ChatMemory()
        self.print_full_prompt = print_full_prompt

    # Public entry point

    def run(self, user_query: str, target_lang: str = "ta") -> Dict[str, Any]:
        """
        Execute the full pipeline for one user query.

        Parameters
        ----------
        user_query  : Raw text from the user (any language).
        target_lang : Output language: "ta" | "si" | "en" | "tan" | "sin"

        Returns
        -------
        dict with keys: html, plain, sources, has_sources,
                        detected_lang, english_query, search_query,
                        tamil_answer, english_answer,
                        blocked, block_reason, guided_category,
                        guided_solution, audio_path, feedback_enabled
        """
        print("\n" + "#" * 70, flush=True)
        print("# CYBER MITRA - RAG PIPELINE START", flush=True)
        print("#" * 70, flush=True)

        # ── ADDED: STEP 0 - Small-talk fast path ──────────────────────────
        # Runs BEFORE language detection, translation, Pinecone, and LLM.
        # Returns instantly for greetings/farewells/thanks.
        small_talk_reply = detect_small_talk(user_query)
        if small_talk_reply is not None:
            print(f"\n[STEP 0] Small-talk detected - returning predefined response.", flush=True)
            html_response = f"<p style='line-height:1.8'>{small_talk_reply}</p>"

            # Generate TTS for the small-talk reply (always Tamil)
            audio_path = _generate_tts_audio(small_talk_reply, target_lang="ta")

            return {
                "html"            : html_response,
                "plain"           : re.sub(r"<[^>]+>", " ", small_talk_reply).strip(),
                "sources"         : [],
                "has_sources"     : False,
                "detected_lang"   : "en",
                "english_query"   : user_query,
                "search_query"    : user_query,
                "tamil_answer"    : small_talk_reply,
                "english_answer"  : "",
                "blocked"         : False,
                "block_reason"    : None,
                "guided_category" : None,
                "guided_solution" : None,
                "audio_path"      : audio_path,    # ADDED
                "feedback_enabled": False,          # ADDED - no feedback for greetings
            }
        # ── END STEP 0 ────────────────────────────────────────────────────

        # ── STEP 1: Receive User Query ────────────────────────────────────
        _step(1, "User Query: %s", user_query)

        # ── STEP 2: Language Detection ────────────────────────────────────
        detected_lang = detect_language(user_query)
        _step(2, "Language Detected: %s", detected_lang.upper())

        # ── STEP 3: Translate to English ──────────────────────────────────
        search_query  = get_search_query(user_query, detected_lang)
        english_query = translate_to_english(user_query, detected_lang)
        _step(3, "Translation to English")
        _sub("Search query (for Pinecone embedding)", search_query[:120])
        _sub("English query (for LLM prompt)", english_query[:120])

        # ── STEP 4: Safety Check ──────────────────────────────────────────
        _step(4, "Safety Check ...")
        safety_result = safety_check(user_query, self.llm)
        if not safety_result.is_safe:
            print(f"    [STEP 4] RESULT: FAIL - {safety_result.issue_type}", flush=True)
            logger.warning("[Pipeline] BLOCKED - safety: %s", safety_result.issue_type)
            return self._blocked_response(
                safety_result.refusal_html, "safety", safety_result.issue_type
            )
        print(f"    [STEP 4] RESULT: PASS (source={safety_result.source})", flush=True)

        # ── STEP 5: Domain Check ──────────────────────────────────────────
        _step(5, "Domain Check (Cyber Safety) ...")
        domain_result = domain_check(user_query, self.llm)
        if not domain_result.in_scope:
            print(f"    [STEP 5] RESULT: FAIL - out of scope", flush=True)
            logger.warning("[Pipeline] BLOCKED - out of scope")
            return self._blocked_response(
                domain_result.refusal_html, "domain", "out_of_scope"
            )
        print(
            f"    [STEP 5] RESULT: PASS - topic={domain_result.topic_category} "
            f"confidence={domain_result.confidence:.2f}",
            flush=True,
        )

        # ── STEP 6: PARALLEL - Retrieval + Categorization ─────────────────
        _step(6, "Parallel Processing: Pinecone Retrieval (6a) + Query Categorization (6b)")

        context_docs: List[Any] = []
        guided_category: Optional[str] = None

        with ThreadPoolExecutor(max_workers=2) as executor:
            fut_retrieve   = executor.submit(self._retrieve_with_logging, search_query)
            fut_categorize = executor.submit(self._classify_guided_category_with_logging, english_query)

            for future in as_completed([fut_retrieve, fut_categorize], timeout=60):
                if future is fut_retrieve:
                    try:
                        context_docs = future.result()
                    except Exception as exc:
                        logger.error("[Pipeline] Retrieval future failed: %s", exc)
                        context_docs = []
                elif future is fut_categorize:
                    try:
                        guided_category = future.result()
                    except Exception as exc:
                        logger.warning("[Pipeline] Categorization future failed: %s", exc)
                        guided_category = None

        # ── STEP 7: Build Prompt ──────────────────────────────────────────
        _step(7, "Building LLM Prompt ...")
        history_section = self.memory.get_history_prompt_section(llm=self.llm)
        print(f"    History injected: {len(history_section)} chars", flush=True)

        context_text = self._build_context_text(context_docs)
        prompt_str = FINAL_ANSWER_PROMPT.format(
            history_section=history_section,
            context=context_text,
            question=english_query,
        )
        print(
            f"    Prompt size: {len(prompt_str)} chars "
            f"(~{_estimate_tokens(prompt_str)} tokens)",
            flush=True,
        )

        if self.print_full_prompt:
            print("\n    -- FULL PROMPT SENT TO LLM --", flush=True)
            for line in prompt_str.splitlines():
                print(f"    {line}", flush=True)
            print("    ------------------------------\n", flush=True)

        # ── STEP 8: LLM Generation ────────────────────────────────────────
        _step(8, "Calling LLM -> Generate English Answer ...")
        english_answer = self._generate_english_answer_from_prompt(prompt_str)
        print(f"\n    -- LLM RAW OUTPUT ({len(english_answer)} chars) --", flush=True)
        print(f"    {english_answer[:800]}{'...' if len(english_answer) > 800 else ''}", flush=True)
        print("    ------------------------------\n", flush=True)

        # ── STEP 9: Guided Category (terminal log only) ───────────────────
        _step(9, "Guided Category: %s", guided_category or "none")
        guided_solution = None

        # ── STEP 10: Translate to Target Language ─────────────────────────
        _step(10, "Translating Output to: %s", target_lang.upper())
        translated_answer = translate_answer_to_language(english_answer, target_lang)
        print(f"\n    -- FINAL TRANSLATED OUTPUT ({target_lang.upper()}) --", flush=True)
        print(f"    {translated_answer[:600]}{'...' if len(translated_answer) > 600 else ''}", flush=True)
        print("    ------------------------------\n", flush=True)

        # ── ADDED: STEP 10b - TTS Audio Generation ────────────────────────
        # Runs AFTER translation so audio matches the final output language.
        # Non-blocking: if gTTS fails for any reason, audio_path = None
        # and the rest of the response is returned unchanged (text-only).
        print("\n    [STEP 10b] Generating TTS audio ...", flush=True)
        audio_path = _generate_tts_audio(translated_answer, target_lang=target_lang)
        if audio_path:
            print(f"    Audio saved: {audio_path}", flush=True)
        else:
            print("    Audio skipped/failed - text-only response.", flush=True)
        # ── END STEP 10b ──────────────────────────────────────────────────

        # ── STEP 11: Format + Persist ─────────────────────────────────────
        _step(11, "Formatting HTML + Persisting to Memory")
        formatted = build_response(translated_answer, context_docs)

        self.memory.add_turn(
            question=user_query,
            answer=formatted["plain"],
            detected_lang=detected_lang,
            english_query=english_query,
        )
        print(f"    Memory updated. Total turns: {len(self.memory)}", flush=True)

        print("\n" + "#" * 70, flush=True)
        print("# PIPELINE DONE", flush=True)
        print("#" * 70 + "\n", flush=True)

        return {
            **formatted,
            "detected_lang"   : detected_lang,
            "english_query"   : english_query,
            "search_query"    : search_query,
            "tamil_answer"    : translated_answer,
            "english_answer"  : english_answer,
            "blocked"         : False,
            "block_reason"    : None,
            "guided_category" : guided_category,
            "guided_solution" : guided_solution,
            "audio_path"      : audio_path,    # ADDED
            "feedback_enabled": True,          # ADDED
        }

    def clear_memory(self) -> None:
        self.memory.clear()

    # Retrieval with per-namespace logging

    def _retrieve_with_logging(self, query: str) -> List[Any]:
        """
        Invoke the retriever and print per-namespace top-3 results.
        Called inside a thread by the parallel executor in STEP 6a.
        """
        print("\n    [STEP 6a] Pinecone Multi-Namespace Retrieval ...", flush=True)
        print(f"    Query: '{query[:80]}'", flush=True)

        try:
            docs = self.retriever.invoke(query) or []
        except Exception as exc:
            logger.error("[Pipeline] Retrieval error: %s", exc)
            print(f"    Retrieval ERROR: {exc}", flush=True)
            return []

        ns_groups: Dict[str, List[Any]] = {}
        for doc in docs:
            ns = doc.metadata.get("namespace", "default")
            ns_groups.setdefault(ns, []).append(doc)

        print(f"\n    Retrieved {len(docs)} total doc(s) across "
              f"{len(ns_groups)} namespace(s):", flush=True)

        for ns, ns_docs in ns_groups.items():
            print(f"\n    Namespace: '{ns}'", flush=True)
            for j, doc in enumerate(ns_docs[:3], 1):
                score = doc.metadata.get("similarity_score", "?")
                snippet = doc.page_content[:150].replace("\n", " ")
                print(f"      Top {j} (score={score}): {snippet}...", flush=True)
            if len(ns_docs) > 3:
                print(f"      ... +{len(ns_docs)-3} more docs in this namespace", flush=True)

        print(f"\n    [STEP 6a] DONE - {len(docs)} doc(s) total", flush=True)
        return docs

    # Categorization with logging

    def _classify_guided_category_with_logging(self, english_query: str) -> Optional[str]:
        """
        Classify the English query into a guided category.
        Called inside a thread by the parallel executor in STEP 6b.
        """
        print("\n    [STEP 6b] Query Categorization (LLM) ...", flush=True)
        category = self._classify_guided_category(english_query)
        print(f"    [STEP 6b] Category Detected: {category or 'none'}", flush=True)
        return category

    # Private helpers

    def _build_context_text(self, docs: List[Any]) -> str:
        if docs:
            parts = []
            for i, doc in enumerate(docs, 1):
                ns     = doc.metadata.get("namespace", "")
                source = doc.metadata.get("source", "")
                label  = f"[Document {i}]"
                if ns:
                    label += f" (namespace: {ns})"
                if source and source.startswith("http"):
                    label += f" (source: {source})"
                parts.append(f"{label}\n{doc.page_content}")
            return "\n\n".join(parts)

        logger.warning("[Pipeline] No context docs - using fallback message.")
        return (
            "No specific documents were found in the knowledge base for this query. "
            "Please answer using general cyber-safety best practices."
        )

    def _generate_english_answer_from_prompt(self, prompt_str: str) -> str:
        """Invoke LLM with a pre-built prompt string. Returns raw English answer."""
        try:
            response = self.llm.invoke(prompt_str)
            answer = (
                response.content.strip()
                if hasattr(response, "content")
                else str(response).strip()
            )
            return answer
        except Exception as exc:
            logger.error("[Pipeline] LLM invocation failed: %s", exc)
            print(f"    LLM ERROR: {exc}", flush=True)
            return REFUSALS["generic_error"]

    def _generate_guided_solution(
        self, english_query: str, category: str
    ) -> Optional[str]:
        """
        Generate a structured guided solution for the matched category.
        Returns a plain English string with numbered steps, or None on failure.
        """
        try:
            prompt_str = GUIDED_SOLUTION_PROMPT.format(
                category=category,
                english_query=english_query,
            )
            response = self.llm.invoke(prompt_str)
            result = (
                response.content.strip()
                if hasattr(response, "content")
                else str(response).strip()
            )
            return result if result else None
        except Exception as exc:
            logger.warning("[Pipeline] Guided solution generation failed: %s", exc)
            print(f"    Guided solution LLM call failed: {exc}", flush=True)
            return None

    def _merge_outputs(
        self, rag_answer: str, guided_solution: Optional[str]
    ) -> str:
        """
        Combine RAG answer and guided solution into one coherent English response.
        If no guided solution, returns RAG answer unchanged.
        """
        if not guided_solution:
            return rag_answer

        merged = (
            f"{rag_answer}\n\n"
            "---------------------------------------\n"
            "Step-by-Step Action Guide:\n"
            "---------------------------------------\n"
            f"{guided_solution}"
        )
        return merged

    def _classify_guided_category(self, english_query: str) -> Optional[str]:
        try:
            prompt_str = GUIDED_CLASSIFIER_PROMPT.format(english_query=english_query)
            response = self.llm.invoke(prompt_str)
            raw = (
                response.content.strip()
                if hasattr(response, "content")
                else str(response).strip()
            )
            category = raw.split("\n")[0].strip().strip("\"'")
            if category in GUIDED_CATEGORY_KEYS:
                logger.info("[Pipeline] Guided category: '%s'", category)
                return category
            logger.debug("[Pipeline] Guided classifier non-match: '%s'", category)
            return None
        except Exception as exc:
            logger.warning("[Pipeline] Guided classification failed: %s", exc)
            return None

    @staticmethod
    def _blocked_response(
        refusal_html: str,
        reason: str,
        issue_type: str = "",
    ) -> Dict[str, Any]:
        """Standardised blocked-response dict."""
        print(f"\n    BLOCKED - reason={reason}  issue={issue_type}", flush=True)
        return {
            "html": (
                "<div class='refusal-box' style='"
                "background:#fff3e0;border-left:4px solid #e65100;"
                "padding:14px 18px;border-radius:4px;'>"
                f"{refusal_html}</div>"
            ),
            "plain"           : re.sub(r"<[^>]+>", " ", refusal_html).strip(),
            "sources"         : [],
            "has_sources"     : False,
            "detected_lang"   : "unknown",
            "english_query"   : "",
            "search_query"    : "",
            "tamil_answer"    : "",
            "english_answer"  : "",
            "blocked"         : True,
            "block_reason"    : reason,
            "guided_category" : None,
            "guided_solution" : None,
            "audio_path"      : None,   # ADDED
            "feedback_enabled": False,  # ADDED
        }