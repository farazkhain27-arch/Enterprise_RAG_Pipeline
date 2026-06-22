"""
Ingestion pipeline: PDF → chunks → ChromaDB embeddings
"""

import os
import argparse
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
#from langchain.text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def load_pdfs(pdf_dir: str) -> list:
    """Load all PDFs from a directory."""
    pdf_path = Path(pdf_dir)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    docs = []
    pdf_files = list(pdf_path.glob("*.pdf"))

    if not pdf_files:
        print(f"⚠️  No PDF files found in {pdf_dir}")
        return docs

    for pdf_file in pdf_files:
        print(f"📄 Loading: {pdf_file.name}")
        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load()

        # Attach source metadata
        for page in pages:
            page.metadata["source_file"] = pdf_file.name

        docs.extend(pages)
        print(f"   → {len(pages)} pages loaded")

    print(f"\n✅ Total pages loaded: {len(docs)}")
    return docs


def chunk_documents(docs: list) -> list:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"✅ Total chunks created: {len(chunks)}")
    return chunks


def index_to_chroma(chunks: list) -> Chroma:
    """Embed chunks and persist to ChromaDB."""
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
    )

    print(f"🔢 Embedding {len(chunks)} chunks → ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    print(f"✅ Indexed to ChromaDB at: {CHROMA_PERSIST_DIR}")
    return vectorstore


def ingest(pdf_dir: str) -> Chroma:
    """Full ingestion pipeline: PDF dir → ChromaDB."""
    print(f"\n{'='*50}")
    print("  ENTERPRISE RAG — INGESTION PIPELINE")
    print(f"{'='*50}\n")

    docs = load_pdfs(pdf_dir)
    if not docs:
        return None

    chunks = chunk_documents(docs)
    vectorstore = index_to_chroma(chunks)

    print(f"\n🚀 Ingestion complete. Ready to query.\n")
    return vectorstore


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB")
    parser.add_argument(
        "--pdf_dir",
        type=str,
        default="data/pdfs",
        help="Directory containing PDF files",
    )
    args = parser.parse_args()
    ingest(args.pdf_dir)
