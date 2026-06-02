from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings
from .vectorstore import build_embeddings


def load_pdf(pdf_path: str) -> list[Document]:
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
    raw_docs = load_pdf(settings.pdf_path)
    chunks = split_documents(raw_docs, settings)

    Chroma.from_documents(
        documents=chunks,
        embedding=build_embeddings(settings),
        collection_name=settings.collection_name,
        persist_directory=settings.persist_dir,
    )
    return len(chunks)
