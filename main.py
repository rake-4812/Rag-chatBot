#!/usr/bin/env python3
"""
Multi-Document RAG Chatbot — CLI

Usage:
    python main.py                                 # start interactive chat
    python main.py --ingest ./docs                 # ingest a directory first
    python main.py --ingest paper.pdf notes.txt    # ingest specific files
    python main.py --list                          # show indexed documents
    python main.py --reset                         # wipe the vector store
"""

import sys
import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.WARNING,   # quiet by default; chatbot logs are INFO
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
# Show our own logs
logging.getLogger("ingestion").setLevel(logging.INFO)
logging.getLogger("chatbot").setLevel(logging.INFO)

from core.ingestion import VectorStore
from core.chatbot import RAGChatbot


BANNER = """
╔══════════════════════════════════════════╗
║     Multi-Document RAG Chatbot           ║
║     Ask questions across your docs       ║
╚══════════════════════════════════════════╝
Commands:  /add <file>   add a document
           /list         show indexed docs
           /clear        clear chat history
           /reset        wipe all documents
           /quit         exit
"""

HELP_TEXT = """
Supported file types: .pdf  .txt  .md

Tips:
  - Ask follow-up questions naturally — the chatbot tracks context
  - Answers cite their source files
  - Use /add to load more documents mid-conversation
"""


def parse_args():
    parser = argparse.ArgumentParser(
        prog="rag-chatbot",
        description="Multi-document RAG chatbot powered by Ollama",
    )
    parser.add_argument(
        "--ingest", nargs="+", metavar="PATH",
        help="Files or directory to ingest before starting chat",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all indexed documents and exit",
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Wipe the vector store and exit",
    )
    parser.add_argument(
        "--model", default="llama3",
        help="Ollama model to use (default: llama3)",
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Number of chunks to retrieve per query (default: 5)",
    )
    parser.add_argument(
        "--db", default="./data/chroma",
        help="Path to ChromaDB storage (default: ./data/chroma)",
    )
    return parser.parse_args()


def ingest_paths(store: VectorStore, paths: list[str]):
    for p in paths:
        path = Path(p)
        if path.is_dir():
            results = store.ingest_directory(path)
            total   = sum(results.values())
            print(f"  Ingested {len(results)} files → {total} chunks total")
        elif path.is_file():
            n = store.ingest_file(path)
            if n > 0:
                print(f"  ✓ {path.name} → {n} chunks")
        else:
            print(f"  ✗ Not found: {p}")


def chat_loop(bot: RAGChatbot, store: VectorStore):
    print(BANNER)

    sources = store.list_sources()
    if sources:
        print(f"Loaded documents ({len(sources)}):")
        for s in sources:
            print(f"  • {s}")
    else:
        print("No documents loaded yet. Use /add <file> to add some.")

    print(f"\nModel: {bot.llm.model}  |  {store.chunk_count} chunks indexed")
    print("─" * 44)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        # ── Commands ──────────────────────────────────────────────────────────

        if user_input.startswith("/"):
            parts   = user_input.split(maxsplit=1)
            command = parts[0].lower()

            if command == "/quit":
                print("Bye.")
                break

            elif command == "/list":
                srcs = store.list_sources()
                if srcs:
                    print(f"\nIndexed documents ({len(srcs)}):")
                    for s in srcs:
                        print(f"  • {s}")
                    print(f"\nTotal chunks: {store.chunk_count}")
                else:
                    print("No documents indexed.")

            elif command == "/add":
                if len(parts) < 2:
                    print("Usage: /add <file_or_directory>")
                else:
                    ingest_paths(store, parts[1].split())

            elif command == "/clear":
                bot.reset_history()
                print("Chat history cleared.")

            elif command == "/reset":
                confirm = input("This will delete all indexed documents. Confirm? (y/N): ")
                if confirm.lower() == "y":
                    store.reset()
                    bot.reset_history()
                    print("Vector store wiped.")

            elif command == "/help":
                print(HELP_TEXT)

            else:
                print(f"Unknown command: {command}. Type /help for options.")

            continue

        # ── Chat ──────────────────────────────────────────────────────────────

        print("\nAssistant: ", end="", flush=True)
        result = bot.chat(user_input)
        print(result["answer"])

        # Show sources used
        if result["sources"]:
            print("\n  Sources:", ", ".join(
                f"{s['source']} ({s['score']})" for s in result["sources"]
            ))


def main():
    args  = parse_args()
    store = VectorStore(persist_dir=args.db)

    if args.reset:
        store.reset()
        print("Vector store wiped.")
        return

    if args.list:
        srcs = store.list_sources()
        if srcs:
            print(f"Indexed documents ({len(srcs)}):")
            for s in srcs:
                print(f"  • {s}")
            print(f"\nTotal chunks: {store.chunk_count}")
        else:
            print("No documents indexed.")
        return

    if args.ingest:
        ingest_paths(store, args.ingest)

    bot = RAGChatbot(
        vector_store=store,
        model=args.model,
        top_k=args.top_k,
    )

    chat_loop(bot, store)


if __name__ == "__main__":
    main()
