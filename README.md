# Enterprise RAG Pipeline

A production-grade Retrieval-Augmented Generation (RAG) system built with LangGraph, ChromaDB, and GPT-4. Designed to mirror real-world enterprise AI deployments.

## Architecture

```
PDF Files
    │
    ▼
┌─────────────────┐
│  Ingestion Node  │  ← PyPDF loader, recursive text splitting
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Indexing Node   │  ← OpenAI embeddings → ChromaDB
└────────┬────────┘
         │
    User Query
         │
         ▼
┌─────────────────┐
│  Retrieval Node  │  ← Similarity search + MMR reranking
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Generation Node  │  ← GPT-4 with grounded prompt
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Eval Node       │  ← Faithfulness + relevance scoring
└─────────────────┘
         │
    Final Answer
```

## Stack
- **Orchestration:** LangGraph
- **Vector Store:** ChromaDB (local)
- **LLM:** OpenAI GPT-4
- **Embeddings:** OpenAI text-embedding-3-small
- **Tracing:** LangSmith
- **Evaluation:** Custom faithfulness + relevance metrics

## Setup

```bash
git clone <repo>
cd enterprise-rag
pip install -r requirements.txt
cp .env.example .env  # Add your API keys
```

## Usage

```bash
# Ingest PDFs
python src/ingest.py --pdf_dir data/pdfs/

# Run RAG pipeline
python src/main.py --query "Your question here"

# Run evaluations
python evals/evaluate.py
```

## Project Structure

```
enterprise-rag/
├── data/pdfs/          # Drop PDFs here
├── vectorstore/        # ChromaDB persisted here
├── src/
│   ├── config.py       # Settings and env vars
│   ├── ingest.py       # PDF ingestion pipeline
│   ├── retriever.py    # ChromaDB retrieval logic
│   ├── graph.py        # LangGraph orchestration
│   └── main.py         # Entry point
└── evals/
    └── evaluate.py     # Evaluation framework
```

## Business Impact

- Reduces time-to-insight from enterprise document repositories
- Grounded answers with source citations eliminate hallucination risk
- Modular LangGraph design allows swapping any component per client needs
- LangSmith tracing provides full observability for production debugging
