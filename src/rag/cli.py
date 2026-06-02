"""Thin CLI layer. Holds ZERO business logic.

The CLI only: parses args, calls `ingest` / `run_pipeline`, and renders
output. All retrieval/LLM logic lives in the importable package, so the same
functions back a future LangGraph, a FastAPI route, or a test — the CLI is
just one of several possible front-ends.

Commands:
    rag ingest [--rebuild]            Build/refresh the Chroma index from the PDF.
    rag ask "question" [--retrieval-only]
                                      Ask a question. With --retrieval-only,
                                      retrieve + score + print chunks and STOP
                                      before any LLM call (no tokens spent).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import get_settings
from .ingestion import ingest as run_ingest
from .pipeline import run_pipeline

app = typer.Typer(add_completion=False, help="LangChain RAG over a PDF handbook.")
console = Console()


@app.command()
def ingest(
    rebuild: bool = typer.Option(
        False, "--rebuild", help="Delete the existing index before ingesting."
    ),
) -> None:
    """Load the PDF, chunk it, embed it, and persist to Chroma."""
    settings = get_settings()

    if rebuild:
        persist = Path(settings.persist_dir)
        if persist.exists():
            shutil.rmtree(persist)
            console.print(f"[yellow]Removed existing index at {persist}[/]")

    console.print(f"Ingesting [cyan]{settings.pdf_path}[/] ...")
    n = run_ingest(settings)
    console.print(f"[green]Indexed {n} chunks[/] into '{settings.collection_name}'.")


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to ask the handbook."),
    retrieval_only: bool = typer.Option(
        False,
        "--retrieval-only",
        help="Retrieve + score chunks and stop. No LLM call, no tokens spent.",
    ),
) -> None:
    settings = get_settings()
    state = run_pipeline(question, settings, retrieval_only=retrieval_only)

    _render_retrieval(state)

    if retrieval_only:
        console.print(
            "\n[dim]--retrieval-only set: stopped before the LLM. "
            "No tokens were spent.[/]"
        )
        return

    console.print(Panel(state.get("answer", ""), title="Answer", border_style="green"))


def _render_retrieval(state: dict) -> None:
    chunks = state.get("scored_chunks", [])

    verdict = "OK" if state.get("retrieval_ok") else "WEAK"
    color = "green" if state.get("retrieval_ok") else "yellow"
    console.print(
        f"\n[bold]Retrieval:[/] [{color}]{verdict}[/] — "
        f"{state.get('retrieval_notes', '')}"
    )

    if not chunks:
        console.print("[red]No chunks retrieved.[/]")
        return

    table = Table(title="Retrieved chunks", show_lines=True)
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("Score", justify="right")
    table.add_column("Source / page")
    table.add_column("Preview")

    for i, c in enumerate(chunks, start=1):
        meta = c["metadata"]
        page = meta.get("page")
        page_str = f"{Path(str(meta.get('source', '?'))).name}"
        if isinstance(page, int):
            page_str += f" p.{page + 1}"
        score = c["score"]
        score_str = f"{score:.3f}" if score is not None else "—"
        preview = c["content"].strip().replace("\n", " ")
        preview = preview[:160] + ("…" if len(preview) > 160 else "")
        table.add_row(str(i), score_str, page_str, preview)

    console.print(table)


if __name__ == "__main__":
    app()
