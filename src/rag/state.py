from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document


class ScoredChunk(TypedDict):
    """A retrieved chunk plus everything needed to *debug* why it was picked."""

    content: str
    metadata: dict
    score: float | None


class RAGState(TypedDict, total=False):
    question: str

    # Filled by the retrieve step
    documents: list[Document]
    scored_chunks: list[ScoredChunk]

    # Filled by the evaluate_retrieval step
    retrieval_ok: bool
    retrieval_notes: str

    # Filled by the generate step
    answer: str

    # Control / bookkeeping
    retrieval_only: bool
