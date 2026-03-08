"""
RAG Chatbot — retrieves relevant chunks then generates a grounded answer via Ollama.
Maintains conversation history for follow-up questions.
"""

import logging
from typing import Optional

from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate

from core.ingestion import VectorStore

log = logging.getLogger("chatbot")

# ── Prompts ────────────────────────────────────────────────────────────────────

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "history", "question"],
    template="""You are a knowledgeable assistant that answers questions strictly based on the provided document excerpts.

Conversation so far:
{history}

Relevant excerpts from the documents:
{context}

Question: {question}

Instructions:
- Answer using only the information in the excerpts above.
- If the excerpts don't contain enough information to answer fully, say so clearly.
- Cite the source filename when referencing specific information (e.g. "According to research_paper.pdf...").
- Be concise but thorough. Use bullet points if listing multiple points.

Answer:""",
)

CONDENSE_PROMPT = PromptTemplate(
    input_variables=["history", "question"],
    template="""Given the conversation history and a follow-up question, rewrite the follow-up as a standalone question that captures full context.

Conversation history:
{history}

Follow-up question: {question}

Standalone question:""",
)


# ── Chatbot ────────────────────────────────────────────────────────────────────

class RAGChatbot:
    """
    Multi-document RAG chatbot.

    Flow per question:
    1. If there's prior history, condense the follow-up into a standalone query
    2. Embed the query and retrieve top-k chunks from ChromaDB
    3. Build a context string from retrieved chunks
    4. Pass context + history + question to the LLM
    5. Return the answer + the source chunks used
    """

    def __init__(
        self,
        vector_store: VectorStore,
        model: str = "llama3",
        top_k: int = 5,
        max_history_turns: int = 6,
    ):
        self.store      = vector_store
        self.top_k      = top_k
        self.max_turns  = max_history_turns
        self.history: list[dict] = []   # [{"role": "user"|"assistant", "content": str}]

        log.info(f"Loading LLM: {model}")
        self.llm = OllamaLLM(model=model, temperature=0.1)

        from langchain.chains import LLMChain
        self.rag_chain      = LLMChain(llm=self.llm, prompt=RAG_PROMPT)
        self.condense_chain = LLMChain(llm=self.llm, prompt=CONDENSE_PROMPT)

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _format_history(self) -> str:
        if not self.history:
            return "None"
        lines = []
        for turn in self.history[-self.max_turns:]:
            prefix = "User" if turn["role"] == "user" else "Assistant"
            lines.append(f"{prefix}: {turn['content']}")
        return "\n".join(lines)

    def _condense_question(self, question: str) -> str:
        """Rewrite a follow-up question as standalone if there's history."""
        if not self.history:
            return question
        try:
            return self.condense_chain.run(
                history=self._format_history(),
                question=question,
            ).strip()
        except Exception:
            return question

    def _build_context(self, chunks: list[dict]) -> str:
        parts = []
        for i, c in enumerate(chunks, 1):
            parts.append(
                f"[{i}] Source: {c['source']} (relevance: {c['score']})\n{c['text']}"
            )
        return "\n\n---\n\n".join(parts)

    # ── Main chat method ───────────────────────────────────────────────────────

    def chat(self, question: str) -> dict:
        """
        Ask a question. Returns:
        {
            "answer":   str,
            "sources":  list of {source, score} dicts,
            "chunks":   full retrieved chunk list,
            "query_used": str  (possibly condensed query)
        }
        """
        if self.store.chunk_count == 0:
            return {
                "answer":     "No documents have been ingested yet. Please add some files first.",
                "sources":    [],
                "chunks":     [],
                "query_used": question,
            }

        # Step 1: condense follow-up into standalone query
        query = self._condense_question(question)
        log.info(f"Query: {query}")

        # Step 2: retrieve relevant chunks
        chunks = self.store.query(query, top_k=self.top_k)
        log.info(f"Retrieved {len(chunks)} chunks")

        if not chunks:
            answer = "I couldn't find any relevant information in the documents for that question."
        else:
            # Step 3: build context and generate answer
            context = self._build_context(chunks)
            answer  = self.rag_chain.run(
                context=context,
                history=self._format_history(),
                question=question,
            ).strip()

        # Step 4: update history
        self.history.append({"role": "user",      "content": question})
        self.history.append({"role": "assistant", "content": answer})

        # Deduplicate sources
        seen    = set()
        sources = []
        for c in chunks:
            if c["source"] not in seen:
                seen.add(c["source"])
                sources.append({"source": c["source"], "score": c["score"]})

        return {
            "answer":     answer,
            "sources":    sources,
            "chunks":     chunks,
            "query_used": query,
        }

    def reset_history(self):
        self.history = []
        log.info("Conversation history cleared")
