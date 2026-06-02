"""Orchestration: the RAG flow expressed as discrete, node-shaped steps.

    question
       |
       v
   retrieve            -> documents + scored_chunks
       |
       v
   evaluate_retrieval  -> retrieval_ok + retrieval_notes
       |
       v
   generate            -> answer   (skipped when retrieval_only)
       |
       v
    result

Each function below has the LangGraph node signature on purpose:

    def step(state: RAGState) -> RAGState (a partial update)

They take the state, do one job, and return only the keys they changed.
Today a plain Python function (`run_pipeline`) sequences them. Tomorrow,
LangGraph's `StateGraph` sequences the *same* functions as nodes — no
rewrite of the step bodies. That is the whole point of this layout.
"""

from __future__ import annotations

from langchain_core.documents import Document

from .config import Settings
from .llm import generate_answer
from .retriever import retrieve_scored
from .state import RAGState


def retrieve(state: RAGState, settings: Settings) -> RAGState:
    chunks = retrieve_scored(state["question"], settings)
    documents = [
        Document(page_content=c["content"], metadata=c["metadata"]) for c in chunks
    ]
    return {"scored_chunks": chunks, "documents": documents}


def evaluate_retrieval(state: RAGState, settings: Settings) -> RAGState:
    chunks = state.get("scored_chunks", [])
    if not chunks:
        return {"retrieval_ok": False, "retrieval_notes": "No chunks retrieved."}

    scores = [c["score"] for c in chunks if c["score"] is not None]
    top = max(scores) if scores else None

    if top is None:
        return {
            "retrieval_ok": True,
            "retrieval_notes": "Retrieved chunks (backend returned no scores).",
        }

    ok = top >= settings.min_relevance
    note = (
        f"Top relevance {top:.3f} "
        f"{'>=' if ok else '<'} threshold {settings.min_relevance:.3f}."
    )
    return {"retrieval_ok": ok, "retrieval_notes": note}


def generate(state: RAGState, settings: Settings) -> RAGState:
    answer = generate_answer(state["question"], state["scored_chunks"], settings)
    return {"answer": answer}


def run_pipeline(
    question: str, settings: Settings, retrieval_only: bool = False
) -> RAGState:
    state: RAGState = {"question": question, "retrieval_only": retrieval_only}

    state.update(retrieve(state, settings))
    state.update(evaluate_retrieval(state, settings))

    if retrieval_only:
        return state

    state.update(generate(state, settings))
    return state
