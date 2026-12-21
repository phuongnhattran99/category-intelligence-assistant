"""search_documents for the planner: passages of the FY2025 10-K, numbered for citation.

The planner asks for 0-2 searches (contract v6.3). Each runs through
app.retrieval.search.search_documents - Cohere Embed v4 and S3 Vectors - with
rerank off (D5, 19/11: on WANDS it moved NDCG@10 by -0.60 points, under the
+2.0 bar, and it is the dearest step of a request under a 3-a-minute quota).
The searches run side by side in threads, since the boto3 calls block.

Passages from two searches are interleaved by rank (first of each, then second
of each, ...), duplicates dropped, and cut to `top_k` in total: two searches do
not double what the answer step reads. The model sees each passage's number,
section and text only. Where it came from - document, URL, distance, which
search found it - goes to the citation, as the sales tool does with query ids.

A search that fails is recorded in the trace, not raised: the other one may
still answer. If every search fails or finds nothing, the graph says so rather
than let the answer step write about the 10-K without it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

from app.retrieval.search import Clients, Passage, SearchResult, search_documents

logger = logging.getLogger(__name__)

TOP_K = 8


@dataclass
class DocumentOutcome:
    documents: list[dict[str, Any]] = field(default_factory=list)  # what the model sees
    citations: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)


def interleave(rankings: list[list[Passage]], limit: int) -> list[tuple[int, Passage]]:
    """(search index, passage) by rank across searches, each passage once."""
    out: list[tuple[int, Passage]] = []
    seen: set[str] = set()
    for rank in range(max((len(r) for r in rankings), default=0)):
        for which, ranking in enumerate(rankings):
            if rank < len(ranking) and ranking[rank].key not in seen:
                seen.add(ranking[rank].key)
                out.append((which, ranking[rank]))
    return out[:limit]


class DocumentSearch:
    def __init__(self, search: Callable[[str], SearchResult], *, top_k: int = TOP_K) -> None:
        self._search, self.top_k = search, top_k

    @classmethod
    def from_settings(cls, settings) -> DocumentSearch:
        clients = Clients.from_settings(settings)
        search = partial(
            search_documents,
            settings=settings,
            clients=clients,
            top_k=TOP_K,
            use_rerank=False,
        )
        return cls(search)

    async def run(self, searches: list[str]) -> DocumentOutcome:
        results = await asyncio.gather(
            *(asyncio.to_thread(self._search, text) for text in searches),
            return_exceptions=True,
        )
        outcome = DocumentOutcome()
        rankings: list[list[Passage]] = []
        for text, result in zip(searches, results, strict=True):
            if isinstance(result, (ClientError, BotoCoreError, ValueError)):
                logger.warning(f"search_documents failed for {text!r}: {result}")
                outcome.trace.append({"search": text, "error": type(result).__name__})
                rankings.append([])
            elif isinstance(result, BaseException):
                raise result
            else:
                outcome.trace.append({"search": text, **result.trace})
                rankings.append(result.passages)
        for n, (which, passage) in enumerate(interleave(rankings, self.top_k), start=1):
            outcome.documents.append({"n": n, "section": passage.section, "text": passage.text})
            outcome.citations.append(
                {
                    "tool": "search_documents",
                    "n": n,
                    **passage.citation(),
                    "fiscal_year": passage.fiscal_year,
                    "key": passage.key,
                    "distance": passage.distance,
                    "search": searches[which],
                    "is_synthetic": False,
                }
            )
        return outcome
