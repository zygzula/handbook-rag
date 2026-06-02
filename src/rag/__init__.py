"""rag — a small, structured LangChain RAG application over a PDF.

Public surface is intentionally thin; orchestration lives in `pipeline`,
configuration in `config`, and the swappable pieces (embeddings, vector
store, retriever, llm) each get their own module so they can be reused
unchanged when the pipeline is reimplemented as a LangGraph.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
