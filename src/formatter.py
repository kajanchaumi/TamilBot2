"""
formatter.py
─────────────────────────────────────────────────────────────────
All response-formatting logic:
  1. format_answer_html()    LLM plain text → browser-ready HTML
  2. extract_source_urls()   pull unique URLs from doc metadata
  3. append_sources_html()   attach a styled source block to HTML
  4. html_to_plain()         strip tags for session storage
  5. build_response()        public one-call convenience function

The formatter is intentionally LLM-agnostic: it receives a raw
string from whatever model is active and returns structured output.
─────────────────────────────────────────────────────────────────
"""

import re
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)



# 1. Text → HTML

def format_answer_html(raw_answer: str) -> str:
    """
    Convert LLM plain-text Tamil output to browser-renderable HTML.

    Transformations
    ───────────────
    • **bold** markdown       → <strong>
    • Numbered list items     → <br><strong>N.</strong> text
    • Bullet markers (-, *, •)→ <br>• text
    • Section headers (word:) → <strong>word:</strong>
    • Double newlines         → paragraph break
    • Single newlines         → <br>
    • 3+ consecutive <br>     → collapsed to 2
    • Sentence boundary gaps  → normalised
    """
    text = raw_answer.strip()

    # Remove any system/template leakage
    text = re.sub(r"நீங்கள் \"சைபர் மித்ரா\".*?பதிலளிக்கவும்:", "", text, flags=re.DOTALL)

    # Bold markdown **…**
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)

    # Numbered list items (1. 2. 3. …)
    text = re.sub(r"(?m)^(\d+)\.\s+", r"<br><strong>\1.</strong> ", text)

    # Bullet markers at line start
    text = re.sub(r"(?m)^[-*•]\s+", r"<br>• ", text)

    # Inline bullet markers (after newline within paragraph)
    text = re.sub(r"\n[-*•]\s+", r"<br>• ", text)

    # Section headers: "SomeLabel:" at end of a line
    text = re.sub(
        r"(?m)^([^\n<]{2,60}:)\s*$",
        r"<br><strong>\1</strong><br>",
        text,
    )

    # Paragraph breaks
    text = text.replace("\n\n", "<br><br>")
    # Remaining single newlines
    text = text.replace("\n", "<br>")
    text = text.replace("\r", "")

    # Collapse 3+ consecutive breaks → two
    text = re.sub(r"(<br\s*/?>){3,}", "<br><br>", text)

    # Sentence-boundary spacing (Tamil full stop + capital, or Tamil script)
    text = re.sub(r"([\.\!\?])([A-ZÀ-ÿ\u0B80-\u0BFF])", r"\1 \2", text)

    return text.strip()



# 2. Source URL extraction


def extract_source_urls(docs: list) -> List[str]:
    """
    Collect unique, valid HTTP(S) source URLs from retrieved doc metadata.

    Returns a de-duplicated list ordered by first appearance.
    """
    seen : set  = set()
    urls : List[str] = []

    for idx, doc in enumerate(docs):
        source = doc.metadata.get("source", "")

        if not source or source in ("Unknown Source", "nan", ""):
            continue

        if source.startswith("http") and source not in seen:
            seen.add(source)
            urls.append(source)
            logger.debug("[Formatter] Doc %d → URL: %s", idx + 1, source)

    logger.info("[Formatter] Extracted %d unique source URL(s).", len(urls))
    return urls



# 3. Append source block


_SOURCE_DIVIDER = (
    "margin-top:18px; padding-top:14px; border-top:2px solid #e0e0e0;"
)
_LINK_STYLE = (
    "color:#0055cc; text-decoration:none; font-weight:500; "
    "word-break:break-all;"
)


def append_sources_html(html_answer: str, urls: List[str]) -> str:
    """
    Append a styled "📚 மூலம் (Sources)" block to *html_answer*.

    Skipped if:
      • No URLs provided
      • A source block already exists in the answer
    """
    if not urls:
        return html_answer

    # Avoid duplicate source blocks
    if "மூலம்" in html_answer or "Sources" in html_answer:
        logger.debug("[Formatter] Source block already present – skipping.")
        return html_answer

    block  = f"<div style='{_SOURCE_DIVIDER}'>"
    block += "<strong style='font-size:1.05em;'>📚 மூலம் (Sources):</strong><br><br>"

    for i, url in enumerate(urls, 1):
        # Shorten display text for very long URLs
        display = url if len(url) <= 80 else url[:77] + "…"
        block  += (
            f"<div style='margin-left:16px; margin-bottom:8px;'>"
            f"{i}. <a href='{url}' target='_blank' rel='noopener noreferrer' "
            f"style='{_LINK_STYLE}'>{display}</a>"
            f"</div>"
        )

    block += "</div>"
    return html_answer + "<br>" + block



# 4. HTML → plain text


def html_to_plain(html: str) -> str:
    """Strip all HTML tags and normalise whitespace for session storage."""
    plain = re.sub(r"<[^>]+>", " ", html)
    plain = plain.replace("&nbsp;", " ")
    plain = re.sub(r"\s+", " ", plain)
    return plain.strip()



# 5. Public one-call interface


def build_response(raw_answer: str, context_docs: list) -> Dict:
    """
    Full formatting pipeline.

    1. Convert raw LLM text → HTML.
    2. Extract source URLs from retrieved docs.
    3. Append source block to HTML.
    4. Produce plain-text copy for session storage.

    Parameters
    ----------
    raw_answer   : Plain-text string returned by the LLM.
    context_docs : Retrieved LangChain Document objects.

    Returns
    -------
    dict with keys:
        html        – HTML string for the browser chat UI.
        plain       – Plain text for session/report storage.
        sources     – List of source URL strings.
        has_sources – Boolean convenience flag.
    """
    html_answer   = format_answer_html(raw_answer)
    source_urls   = extract_source_urls(context_docs)
    html_with_src = append_sources_html(html_answer, source_urls)
    plain_text    = html_to_plain(html_with_src)

    return {
        "html"       : html_with_src,
        "plain"      : plain_text,
        "sources"    : source_urls,
        "has_sources": bool(source_urls),
    }
