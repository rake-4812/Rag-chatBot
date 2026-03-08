"""
Document ingestion pipeline.
Loads PDFs, text files, and markdown → chunks → embeds → stores in ChromaDB.
"""

import re
import logging
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import fitz  # PyMuPDF

log = logging.getLogger("ingestion")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

CHUNK_SIZE    = 500   # words per chunk
CHUNK_OVERLAP = 50    # word overlap between chunks


# ── Text extraction ────────────────────────────────────────────────────────────

def extract_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        doc  = fitz.open(str(file_path))
        text = "\n\n".join(page.get_text() for page in doc)
        doc.close()
        return text

    if suffix in (".txt", ".md"):
        return file_path.read_text(encoding="utf-8", errors="ignore")

    raise ValueError(f"Unsupported file type: {suffix}")


# ── Chunking ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, source: str) -> list[dict]:
    """
    Split text into overlapping word-window chunks.
    Returns list of dicts: {text, source, chunk_index}
    """
    # Normalise whitespace
    text  = re.sub(r"\n{3,}", "\n\n", text).strip()
    words = text.split()

    chunks = []
    start  = 0

    while start < len(words):
        end        = min(start + CHUNK_SIZE, len(words))
        chunk_text = " ".join(words[start:end])

        # Skip chunks that are mostly whitespace or very short
        if len(chunk_text.strip()) > 80:
            chunks.append({
                "text":        chunk_text,
                "source":      source,
                "chunk_index": len(chunks),
            })

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# ── Vector store ───────────────────────────────────────────────────────────────

class VectorStore:
    """
    Wraps ChromaDB + SentenceTransformer embeddings.
    Provides ingest() and query() methods.
    """

    def __init__(
        self,
        persist_dir: str = "./data/chroma",
        collection_name: str = "documents",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        log.info(f"Loading embedding model: {embedding_model}")
        self.embedder = SentenceTransformer(embedding_model)

        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        log.info(f"Vector store ready — {self.collection.count()} chunks indexed")

    # ── Ingest ─────────────────────────────────────────────────────────────────

    def ingest_file(self, file_path: str | Path) -> int:
        """
        Load, chunk, embed and store a single file.
        Returns number of chunks added.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file: {path.suffix}")

        log.info(f"Ingesting: {path.name}")

        # Check if already indexed
        existing = self.collection.get(where={"source": path.name})
        if existing["ids"]:
            log.info(f"  {path.name} already indexed ({len(existing['ids'])} chunks) — skipping")
            return 0

        text   = extract_text(path)
        chunks = chunk_text(text, source=path.name)

        if not chunks:
            log.warning(f"  No usable text extracted from {path.name}")
            return 0

        # Embed all chunks at once (batched)
        texts      = [c["text"] for c in chunks]
        embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()

        ids        = [f"{path.stem}__chunk_{c['chunk_index']}" for c in chunks]
        metadatas  = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        log.info(f"  ✓ Added {len(chunks)} chunks from {path.name}")
        return len(chunks)

    def ingest_directory(self, directory: str | Path) -> dict[str, int]:
        """Ingest all supported files in a directory."""
        directory = Path(directory)
        results   = {}

        for file in sorted(directory.iterdir()):
            if file.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    n = self.ingest_file(file)
                    results[file.name] = n
                except Exception as e:
                    log.error(f"  Failed to ingest {file.name}: {e}")
                    results[file.name] = 0

        return results

    # ── Query ──────────────────────────────────────────────────────────────────

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        """
        Embed a question and retrieve the top-k most relevant chunks.

        Returns list of dicts: {text, source, chunk_index, score}
        """
        embedding = self.embedder.encode([question], show_progress_bar=False).tolist()

        results = self.collection.query(
            query_embeddings=embedding,
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text":        doc,
                "source":      meta["source"],
                "chunk_index": meta["chunk_index"],
                "score":       round(1 - dist, 4),   # cosine similarity
            })

        return chunks

    # ── Utils ──────────────────────────────────────────────────────────────────

    def list_sources(self) -> list[str]:
        """Return deduplicated list of ingested source filenames."""
        if self.collection.count() == 0:
            return []
        all_meta = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted(set(m["source"] for m in all_meta))

    def delete_source(self, filename: str) -> int:
        """Remove all chunks from a specific file."""
        existing = self.collection.get(where={"source": filename})
        if not existing["ids"]:
            return 0
        self.collection.delete(ids=existing["ids"])
        log.info(f"Removed {len(existing['ids'])} chunks for {filename}")
        return len(existing["ids"])

    def reset(self):
        """Wipe the entire collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        log.info("Vector store reset")

    @property
    def chunk_count(self) -> int:
        return self.collection.count()
