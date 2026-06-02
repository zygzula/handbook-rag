# rag-handbook

A small, deliberately-structured **LangChain RAG** application that answers
questions about a PDF (an employee handbook) grounded in retrieved context —
designed so the orchestration can later be lifted into **LangGraph** with
minimal change.

> Built as an interview showcase: small enough to read in 10 minutes, shaped
> the way a backend engineer would actually structure it.

## What it demonstrates

- A clean **ingestion (write) vs. query (read)** split.
- Retrieval, LLM invocation, config, and CLI all **isolated** behind their
  own modules — no business logic in the CLI.
- A **shared `TypedDict` state** threaded through node-shaped step functions
  (`retrieve → evaluate_retrieval → generate`), which is the LangGraph state
  model, so migration is mechanical.
- A `--retrieval-only` **debug mode** to inspect retrieval quality (chunks,
  similarity scores, metadata) **without spending any LLM tokens.**

## Architecture

```
question
   │
   ▼
retrieve            embed question → Chroma similarity search → scored chunks
   │
   ▼
evaluate_retrieval  cheap quality gate (top score vs. threshold) — future
   │                LangGraph conditional edge
   ▼
generate            LCEL chain: prompt | ChatOpenAI | parser  (skipped in
   │                --retrieval-only mode)
   ▼
answer
```

## Project layout

```
src/rag/
├── config.py       Typed settings (pydantic-settings) — one source of truth
├── state.py        RAGState TypedDict — the seam for LangGraph
├── vectorstore.py  Embeddings + Chroma factories (consistent read/write)
├── ingestion.py    PDF → split → embed → persist  (write path)
├── retriever.py    Question → scored chunks        (read path, no LLM)
├── prompts.py      Grounding prompt template
├── llm.py          The single isolated LLM call (LCEL chain)
├── pipeline.py     Node-shaped steps + sequencer (LangGraph will replace this)
└── cli.py          Thin Typer front-end, zero business logic
data/               Drop employee_handbook.pdf here
```

### Why these choices

| Decision | Reason |
|---|---|
| Split read/write paths | Different lifecycles: ingest rarely, query constantly. |
| `chunk_size=1000` | Keeps a policy paragraph coherent, still one focused idea per vector. |
| `chunk_overlap=150` (~15%) | Stops answers that straddle a boundary from being cut. |
| `RecursiveCharacterTextSplitter` | Splits on semantic boundaries before hard cuts. |
| Chroma | Persists locally, no Docker/services — runs on a laptop. |
| `k=4` similarity search | Enough context for a focused answer without diluting the prompt. |
| `temperature=0` | Factual Q&A wants determinism. |
| Grounding prompt | "Answer only from context, else say you don't know" — anti-hallucination. |
| `TypedDict` state | The exact shape LangGraph expects. |

## Setup

```bash
uv sync                       # create venv + install from pyproject
cp .env.example .env          # then add your OPENAI_API_KEY
# put a PDF at data/employee_handbook.pdf (or set RAG_PDF_PATH)
```

Works with any **OpenAI-compatible** endpoint — set `OPENAI_BASE_URL` for
Azure / vLLM / a local proxy.

## Usage

```bash
# 1. Build the vector index from the PDF
uv run rag ingest                 # add --rebuild to wipe and re-index

# 2. Ask a question (full RAG: retrieve → evaluate → generate)
uv run rag ask "How many vacation days do new employees get?"

# 3. Debug retrieval ONLY — no LLM call, no tokens spent
uv run rag ask "vacation policy" --retrieval-only
```

`--retrieval-only` still loads Chroma, embeds the question, and runs the
search; it prints the ranked chunks with **scores + source/page metadata**
and then stops before the LLM. Use it to tune chunking/`k`/threshold against
retrieval quality without paying for generation.

## Natural next step: LangGraph

The three functions in `pipeline.py` already have the node signature
`(state) -> partial state`. To migrate:

1. Build a `StateGraph(RAGState)`.
2. `add_node("retrieve", ...)`, `add_node("evaluate", ...)`,
   `add_node("generate", ...)` — reusing the existing bodies.
3. Replace the `if retrieval_only` branch with a **conditional edge** out of
   `evaluate`: route to `generate` when retrieval is OK, or to `END` /
   a `rewrite_query` node when it's weak.
4. Add memory/checkpointing for multi-turn chat.

Nothing in `retriever.py`, `llm.py`, `vectorstore.py`, or `config.py` needs
to change.
