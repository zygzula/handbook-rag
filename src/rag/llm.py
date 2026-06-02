from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from .config import Settings
from .prompts import ANSWER_PROMPT
from .state import ScoredChunk


def _build_chat_model(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0,
    )


def format_context(chunks: list[ScoredChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        page = c["metadata"].get("page")
        page_str = f" (page {page + 1})" if isinstance(page, int) else ""
        blocks.append(f"[{i}]{page_str} {c['content']}")
    return "\n\n".join(blocks)


def generate_answer(
    question: str, chunks: list[ScoredChunk], settings: Settings
) -> str:
    chain = ANSWER_PROMPT | _build_chat_model(settings) | StrOutputParser()
    return chain.invoke({"question": question, "context": format_context(chunks)})
