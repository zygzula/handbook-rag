from __future__ import annotations

from .config import Settings
from .state import ScoredChunk
from .vectorstore import build_vectorstore


def retrieve_scored(question: str, settings: Settings) -> list[ScoredChunk]:
    store = build_vectorstore(settings)
    results = store.similarity_search_with_relevance_scores(
        question, k=settings.retrieval_k
    )

    scored: list[ScoredChunk] = []
    for doc, score in results:
        scored.append(
            ScoredChunk(
                content=doc.page_content,
                metadata=dict(doc.metadata),
                score=float(score) if score is not None else None,
            )
        )
    return scored
