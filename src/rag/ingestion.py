"""Ingestion (the write path): PDF -> chunks -> embeddings -> Chroma.

Separated from the query path because it has a totally different lifecycle:
ingestion runs occasionally (when the source document changes), querying runs
constantly. Conflating them is a common tutorial smell.

Chunking defaults and the *why*:
- chunk_size=1000 chars: large enough to keep a policy paragraph intact so
  the LLM has coherent context, small enough that a single embedding vector
  still represents one focused idea (better retrieval precision).
- chunk_overlap=150 chars (~15%): carries a sentence or two across the
  boundary so an answer that straddles two chunks isn't cut in half.
- RecursiveCharacterTextSplitter: splits on the most semantic boundary it
  can (paragraph -> line -> sentence -> word) before falling back to a hard
  cut. This keeps chunks readable far better than a naive fixed-width split.
"""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings
from .vectorstore import build_embeddings


def load_pdf(pdf_path: str) -> list[Document]:
    """Load a PDF into one Document per page.

    PyPDFLoader attaches `source` and `page` metadata automatically, which we
    later surface in debug output and answer citations.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found at {path!r}. Set RAG_PDF_PATH or drop the file in data/."
        )
    return PyPDFLoader(str(path)).load()


def split_documents(docs: list[Document], settings: Settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        # Most-semantic-first separators; "" is the last-resort hard cut.
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,  # records char offset in metadata -> debuggable
    )
    return splitter.split_documents(docs)


def ingest(settings: Settings) -> int:
    """Full ingestion run. Returns the number of chunks indexed.

    Idempotent-ish for a demo: we point at a persisted collection and add the
    chunks. For a clean rebuild, delete RAG_PERSIST_DIR first (the CLI exposes
    `--rebuild`).
    """
    raw_docs = load_pdf(settings.pdf_path)
    chunks = split_documents(raw_docs, settings)

    Chroma.from_documents(
        documents=chunks,
        embedding=build_embeddings(settings),
        collection_name=settings.collection_name,
        persist_directory=settings.persist_dir,
    )
    return len(chunks)
