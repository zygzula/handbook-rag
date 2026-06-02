from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about a company's "
    "employee handbook. Answer using ONLY the provided context. If the answer "
    "is not contained in the context, say you don't know based on the "
    "handbook — do not invent policy. Cite the page number(s) you used."
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Question:\n{question}\n\n"
            "Context (each block is a retrieved handbook excerpt):\n{context}",
        ),
    ]
)
