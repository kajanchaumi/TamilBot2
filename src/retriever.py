"""
retriever.py  (v4 – PrivateAttr-free, parallel namespace search)
─────────────────────────────────────────────────────────────────
ROOT CAUSE OF 'ModelPrivateAttr has no attribute query'
────────────────────────────────────────────────────────
Pydantic PrivateAttr is unreliable inside LangChain's BaseRetriever
because LangChain compiles its models in Pydantic v1-compatibility
mode.  In that mode:

  • model_post_init()  → never called  (v2-only hook)
  • object.__setattr__()  → writes to __dict__ but self._index
    still reads back the PrivateAttr *descriptor* object instead
    of the stored value, because Pydantic v1's __getattribute__
    intercepts the lookup before reaching __dict__.

THE FIX: remove PrivateAttr completely.
Use a module-level _INDEX_CACHE dict instead.  The Pinecone Index
object is created once per index_name (lazy, on first query) and
reused forever.  This is completely invisible to Pydantic and works
identically under v1, v2, and any LangChain version.

Also fixed
──────────
• Sequential namespace loop → ThreadPoolExecutor (true parallel).
• get_relevant_documents() → invoke()  (deprecation in pipeline.py).
─────────────────────────────────────────────────────────────────
"""

import logging
import os
from concurrent.futures import (
    ThreadPoolExecutor,
    TimeoutError as FutureTimeoutError,
    as_completed,
)
from typing import Any, Dict, List, Optional

from langchain.schema import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.retrievers import BaseRetriever
from pinecone import Pinecone

from config import RETRIEVER_TOP_K, RETRIEVER_TOP_K_PER_NS

logger = logging.getLogger(__name__)

# ── Tunable constants ────────────────────────────────────────────
_TIMEOUT_SECONDS: float = 10.0
_DEFAULT_MAX_WORKERS: int = min(32, (os.cpu_count() or 1) + 4)

# ── Module-level Pinecone index cache ────────────────────────────
# Keyed by index_name.  Created once on first query, then reused.
# Avoids PrivateAttr entirely — Pydantic never sees this dict.
_INDEX_CACHE: Dict[str, Any] = {}


def _get_pinecone_index(index_name: str) -> Any:
    """
    Return a cached Pinecone Index object for *index_name*.

    Creates the Pinecone client and index on the very first call,
    then returns the same object on every subsequent call.
    Thread-safe for reads; worst case is two simultaneous first-calls
    both creating the index object (harmless — same result).
    """
    if index_name not in _INDEX_CACHE:
        api_key = os.environ.get("PINECONE_API_KEY", "")
        if not api_key:
            raise ValueError(
                "[Retriever] PINECONE_API_KEY is not set in environment."
            )
        pc = Pinecone(api_key=api_key)
        _INDEX_CACHE[index_name] = pc.Index(index_name)
        logger.info(
            "[Retriever] Pinecone index '%s' connected and cached.", index_name
        )
    return _INDEX_CACHE[index_name]


# ─────────────────────────────────────────────────────────────────
# Namespace discovery helper
# ─────────────────────────────────────────────────────────────────

def list_namespaces(pc: Pinecone, index_name: str) -> List[str]:
    """
    Return all namespace strings found in *index_name*.
    Falls back to [''] (Pinecone default namespace) on any error.
    """
    try:
        stats      = pc.Index(index_name).describe_index_stats()
        namespaces = list(stats.get("namespaces", {}).keys())

        if not namespaces:
            logger.warning(
                "[Retriever] No namespaces in '%s' – using default ('').",
                index_name,
            )
            return [""]

        logger.info(
            "[Retriever] Discovered %d namespace(s) in '%s': %s",
            len(namespaces), index_name, namespaces,
        )
        return namespaces

    except Exception as exc:
        logger.error(
            "[Retriever] Could not list namespaces for '%s': %s – using default.",
            index_name, exc,
        )
        return [""]


# ─────────────────────────────────────────────────────────────────
# Multi-namespace retriever
# ─────────────────────────────────────────────────────────────────

class MultiNamespaceRetriever(BaseRetriever):
    """
    LangChain retriever that searches multiple Pinecone namespaces
    IN PARALLEL and returns globally re-ranked top-K documents.

    Parameters
    ----------
    index_name   : Name of the Pinecone index.
    embeddings   : LangChain embeddings object (multilingual-e5-large).
    namespaces   : List of namespace strings to search.
    k            : Global top-K documents returned to the caller.
    top_k_per_ns : Candidate count fetched per namespace before merge.
    num_workers  : Thread-pool size. Default = min(32, cpu_count+4).
                   Set to 1 to force sequential (useful for debugging).

    NOTE — no PrivateAttr used here intentionally.
    The Pinecone index object lives in the module-level _INDEX_CACHE
    dict and is fetched by _get_pinecone_index(self.index_name).
    """

    # All fields are plain Pydantic fields — no PrivateAttr at all.
    index_name   : str
    embeddings   : Any
    namespaces   : List[str]
    top_k_per_ns : int = 3                    # top 3 per namespace → all go to LLM
    num_workers  : int = _DEFAULT_MAX_WORKERS

    class Config:
        arbitrary_types_allowed = True

    # ─────────────────────────────────────────────────────────────
    # Per-namespace worker  (runs inside a thread)
    # ─────────────────────────────────────────────────────────────

    def _query_namespace(
        self,
        ns          : str,
        query_vector: List[float],
    ) -> List[Dict]:
        """
        Query a SINGLE namespace and return a list of hit dicts.

        Fetches the Pinecone index from the module-level cache —
        no PrivateAttr, no Pydantic involvement.

        Catches all exceptions internally so one failing namespace
        never blocks the results from other namespaces.

        Returns
        -------
        List of {"score": float, "doc": Document} dicts.
        """
        label = ns if ns else "[default]"
        hits: List[Dict] = []

        try:
            # This is the key change: fetch from module cache, not self._index
            index = _get_pinecone_index(self.index_name)

            result  = index.query(
                vector           = query_vector,
                top_k            = self.top_k_per_ns,
                namespace        = ns,
                include_metadata = True,
            )
            matches = result.get("matches", [])

            if matches:
                logger.info(
                    "[Retriever]  ✓ %-25s → %d hit(s)  best=%.4f",
                    label, len(matches), matches[0]["score"],
                )
            else:
                logger.info("[Retriever]  – %-25s → 0 hits", label)

            for m in matches:
                meta = dict(m.get("metadata", {}))
                meta["namespace"]        = ns or "default"
                meta["similarity_score"] = round(m["score"], 4)
                hits.append({
                    "score": m["score"],
                    "doc"  : Document(
                        page_content = meta.pop("text", ""),
                        metadata     = meta,
                    ),
                })

        except Exception as exc:
            logger.error("[Retriever]  ✗ %-25s → %s", label, exc)

        return hits

    # ─────────────────────────────────────────────────────────────
    # Parallel fan-out search
    # ─────────────────────────────────────────────────────────────

    def _search_all_namespaces(self, query: str) -> List[Document]:
        """
        Full parallel pipeline:

        Step 1 – Embed query ONCE on the main thread.
                 HuggingFace embedding models are not thread-safe,
                 so this must happen before the thread pool starts.

        Step 2 – Submit one _query_namespace() future per namespace.
                 All Pinecone HTTP requests fly out simultaneously.

        Step 3 – Collect results with as_completed() + per-future
                 timeout so a single slow namespace cannot stall
                 the whole response.

        Step 4 – De-duplicate (same chunk in multiple namespaces →
                 keep highest-scoring copy), globally re-rank,
                 truncate to k.
        """
        logger.info(
            "[Retriever] Parallel search | %d namespace(s) | query='%s'",
            len(self.namespaces), query[:80],
        )

        # ── Step 1: embed on main thread ─────────────────────────
        query_vector: List[float] = self.embeddings.embed_query(query)

        # ── Step 2: fan out ──────────────────────────────────────
        all_hits: List[Dict] = []
        # Never spin up more threads than actual namespaces.
        effective_workers = min(self.num_workers, len(self.namespaces))

        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_ns = {
                executor.submit(self._query_namespace, ns, query_vector): ns
                for ns in self.namespaces
            }

            # ── Step 3: collect with timeout ─────────────────────
            for future in as_completed(
                future_to_ns,
                timeout=_TIMEOUT_SECONDS * len(self.namespaces),
            ):
                ns    = future_to_ns[future]
                label = ns if ns else "[default]"
                try:
                    hits = future.result(timeout=_TIMEOUT_SECONDS)
                    all_hits.extend(hits)
                except FutureTimeoutError:
                    logger.error(
                        "[Retriever]  ✗ %-25s → timed out after %.1fs",
                        label, _TIMEOUT_SECONDS,
                    )
                except Exception as exc:
                    logger.error(
                        "[Retriever]  ✗ %-25s → future error: %s", label, exc
                    )

        logger.info(
            "[Retriever] Collected %d raw hit(s) across all namespaces.",
            len(all_hits),
        )

        # ── Step 4a: de-duplicate by page_content ────────────────
        # Same chunk may exist in multiple namespaces; keep best score.
        seen: Dict[str, Dict] = {}
        for hit in all_hits:
            content = hit["doc"].page_content
            if content not in seen or hit["score"] > seen[content]["score"]:
                seen[content] = hit
        deduped = list(seen.values())

        # ── Step 4b: sort by score — NO global truncation ────────
        # Every top-3-per-namespace result is returned so the LLM
        # can see and reason over the full cross-namespace evidence.
        deduped.sort(key=lambda h: h["score"], reverse=True)

        if deduped:
            logger.info(
                "[Retriever] Returning ALL %d unique doc(s) across %d namespace(s) "
                "(score %.4f – %.4f)",
                len(deduped), len(self.namespaces),
                deduped[0]["score"], deduped[-1]["score"],
            )
        else:
            logger.warning(
                "[Retriever] No documents returned for query='%s'", query
            )

        return [h["doc"] for h in deduped]

    # ─────────────────────────────────────────────────────────────
    # LangChain ABC hook
    # ─────────────────────────────────────────────────────────────

    def _get_relevant_documents(
        self,
        query      : str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        return self._search_all_namespaces(query)


# ─────────────────────────────────────────────────────────────────
# Factory function
# ─────────────────────────────────────────────────────────────────

def build_retriever(
    index_name  : str,
    embeddings  : Any,
    top_k_per_ns: int                 = 3,
    namespaces  : Optional[List[str]] = None,
    num_workers : int                 = _DEFAULT_MAX_WORKERS,
) -> MultiNamespaceRetriever:
    """
    Build and return a ready-to-use MultiNamespaceRetriever.

    Parameters
    ----------
    index_name   : Pinecone index name.
    embeddings   : LangChain embeddings (multilingual-e5-large).
    top_k_per_ns : Results fetched per namespace (default 3).
                   All results are returned to the LLM — no global
                   truncation.  Total docs = top_k_per_ns × namespaces
                   (minus any duplicates across namespaces).
    namespaces   : Explicit list; auto-discovered from Pinecone if None.
    num_workers  : Thread-pool size (set to 1 to debug sequentially).
    """
    api_key = os.environ.get("PINECONE_API_KEY", "")
    pc      = Pinecone(api_key=api_key)

    if namespaces is None:
        namespaces = list_namespaces(pc, index_name)

    # Pre-warm the cache so the first query has no cold-start delay.
    _get_pinecone_index(index_name)

    retriever = MultiNamespaceRetriever(
        index_name   = index_name,
        embeddings   = embeddings,
        namespaces   = namespaces,
        top_k_per_ns = top_k_per_ns,
        num_workers  = num_workers,
    )

    logger.info(
        "[Retriever] Ready | index='%s'  namespaces=%s  top_k_per_ns=%d  workers=%d",
        index_name, namespaces, top_k_per_ns, num_workers,
    )
    return retriever