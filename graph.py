"""
LangGraph orchestration: defines the RAG pipeline as a state graph.

Nodes:
  retrieve  → fetch relevant chunks from ChromaDB
  generate  → GPT-4 grounded answer generation
  evaluate  → faithfulness + relevance scoring

Flow:
  START → retrieve → generate → evaluate → END
"""

from typing import TypedDict, List
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from config import OPENAI_API_KEY, OPENAI_MODEL
from retriever import retrieve, format_context


# ─── State Schema ────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    query: str
    retrieved_docs: List[Document]
    context: str
    answer: str
    sources: List[str]
    eval_scores: dict


# ─── Node: Retrieve ───────────────────────────────────────────────────────────

def retrieve_node(state: RAGState) -> RAGState:
    """Retrieve relevant chunks from ChromaDB."""
    print(f"\n🔍 Retrieving chunks for: '{state['query']}'")
    docs = retrieve(state["query"])
    context = format_context(docs)

    sources = list({
        f"{doc.metadata.get('source_file', 'Unknown')} (p.{doc.metadata.get('page', '?')})"
        for doc in docs
    })

    print(f"   → {len(docs)} chunks retrieved from {len(sources)} source(s)")
    return {
        **state,
        "retrieved_docs": docs,
        "context": context,
        "sources": sources,
    }


# ─── Node: Generate ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an enterprise AI assistant. Answer the user's question using ONLY the provided context.

Rules:
- Be precise and professional
- If the answer is not in the context, say "I couldn't find this in the provided documents."
- Always cite which source(s) your answer comes from
- Do not fabricate information

Context:
{context}"""

def generate_node(state: RAGState) -> RAGState:
    """Generate a grounded answer using GPT-4."""
    print(f"\n🤖 Generating answer with {OPENAI_MODEL}...")

    llm = ChatOpenAI(
        model=OPENAI_MODEL,
        openai_api_key=OPENAI_API_KEY,
        temperature=0,
        streaming=False,
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT.format(context=state["context"])),
        HumanMessage(content=state["query"]),
    ]

    response = llm.invoke(messages)
    answer = response.content
    print(f"   → Answer generated ({len(answer)} chars)")

    return {**state, "answer": answer}


# ─── Node: Evaluate ───────────────────────────────────────────────────────────

EVAL_PROMPT = """You are an objective evaluator for a RAG system. Score the answer on two dimensions:

1. FAITHFULNESS (0.0–1.0): Is the answer grounded in the context? Does it avoid hallucination?
2. RELEVANCE (0.0–1.0): Does the answer directly address the user's question?

Context provided to the model:
{context}

User question:
{query}

Model answer:
{answer}

Respond ONLY in this exact JSON format (no markdown, no explanation):
{{"faithfulness": 0.0, "relevance": 0.0, "reasoning": "brief explanation"}}"""

def evaluate_node(state: RAGState) -> RAGState:
    """Evaluate the generated answer for faithfulness and relevance."""
    print(f"\n📊 Evaluating answer quality...")

    llm = ChatOpenAI(
        model=OPENAI_MODEL,
        openai_api_key=OPENAI_API_KEY,
        temperature=0,
    )

    prompt = EVAL_PROMPT.format(
        context=state["context"],
        query=state["query"],
        answer=state["answer"],
    )

    response = llm.invoke([HumanMessage(content=prompt)])

    import json
    try:
        scores = json.loads(response.content)
    except json.JSONDecodeError:
        scores = {"faithfulness": -1, "relevance": -1, "reasoning": "Eval parse failed"}

    print(f"   → Faithfulness: {scores.get('faithfulness')}")
    print(f"   → Relevance:    {scores.get('relevance')}")
    print(f"   → Reasoning:    {scores.get('reasoning')}")

    return {**state, "eval_scores": scores}


# ─── Build Graph ──────────────────────────────────────────────────────────────

def build_rag_graph() -> StateGraph:
    """Compile the LangGraph RAG pipeline."""
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("evaluate", evaluate_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "evaluate")
    graph.add_edge("evaluate", END)

    return graph.compile()


# ─── Run ──────────────────────────────────────────────────────────────────────

def run_rag(query: str) -> RAGState:
    """Run the full RAG pipeline for a given query."""
    app = build_rag_graph()
    initial_state: RAGState = {
        "query": query,
        "retrieved_docs": [],
        "context": "",
        "answer": "",
        "sources": [],
        "eval_scores": {},
    }
    return app.invoke(initial_state)
