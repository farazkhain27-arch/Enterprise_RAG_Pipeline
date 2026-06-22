"""
Retrieval layer: query → ChromaDB → ranked chunks
"""

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    TOP_K,
    RETRIEVAL_MODE,
)


def get_vectorstore() -> Chroma:
    """Load existing ChromaDB vectorstore."""
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
    )
    return Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )


def get_retriever(vectorstore: Chroma = None):
    """
    Return a retriever with MMR or similarity search.
    MMR (Maximal Marginal Relevance) reduces redundancy in results.
    """
    if vectorstore is None:
        vectorstore = get_vectorstore()

    if RETRIEVAL_MODE == "mmr":
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": TOP_K,
                "fetch_k": TOP_K * 3,  # Fetch more, then rerank
                "lambda_mult": 0.7,    # 1.0 = pure similarity, 0.0 = pure diversity
            },
        )
    else:
        return vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": TOP_K},
        )


def retrieve(query: str, vectorstore: Chroma = None) -> list:
    """Retrieve relevant chunks for a query."""
    retriever = get_retriever(vectorstore)
    docs = retriever.invoke(query)
    return docs


def format_context(docs: list) -> str:
    """Format retrieved docs into a single context string."""
    context_parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source_file", "Unknown")
        page = doc.metadata.get("page", "?")
        context_parts.append(
            f"[Source {i}: {source}, Page {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(context_parts)
