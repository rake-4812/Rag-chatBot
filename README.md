# Multi-Document RAG Chatbot

A local chatbot that answers questions from your own documents — PDFs, research papers, text files. Uses RAG (Retrieval-Augmented Generation) so answers are grounded in what's actually in your files, not just what the model was trained on.

```
$ python main.py --ingest machine_learning_book.pdf research_paper.pdf notes.txt

You: What are the key differences between CNN and Transformer?
Assistant: According to machine_learning_book.pdf, CNNs use...
```

Everything runs locally via Ollama. No data leaves your machine.

## How it works

When you upload documents, they get split into chunks, each chunk is converted into a vector embedding (a numerical representation of its meaning) and stored in a local ChromaDB database.

When you ask a question, the question is embedded the same way and the most semantically similar chunks are retrieved. Those chunks are then passed to the LLM as context, so it can answer based on your documents rather than from memory.

```
Your question
     │
     ▼
[Embed question] ──► ChromaDB similarity search ──► top-k relevant chunks
                                                              │
                                                              ▼
                                               LLM answers using those chunks
```

Follow-up questions work too — the chatbot condenses context from conversation history into a standalone query before searching.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.ai) running locally

```bash
ollama pull llama3
```

## Setup

```bash
git clone <your-repo-url>
cd rag-chatbot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run will also download the embedding model (`all-MiniLM-L6-v2`, ~90MB) from HuggingFace automatically.

## Usage

```bash
# ingest files then start chatting
python main.py --ingest paper.pdf notes.txt

# ingest a whole folder
python main.py --ingest ./my-docs

# use a different model
python main.py --ingest ./docs --model mistral

# just start chatting (if you've already ingested before — data persists)
python main.py
```

Once in the chat, you can also use:

```
/add <file>   add a document without restarting
/list         see what's currently indexed
/clear        reset conversation history
/reset        wipe all documents from the store
/quit         exit
```

| flag | default | description |
|---|---|---|
| `--model` | `llama3` | any model in Ollama |
| `--top-k` | `5` | chunks retrieved per question |
| `--db` | `./data/chroma` | where ChromaDB stores its data |

## Supported file types

- `.pdf` — parsed with PyMuPDF
- `.txt` — plain text
- `.md` — markdown

## Project structure

```
rag-chatbot/
├── main.py
├── requirements.txt
├── core/
│   ├── ingestion.py     # text extraction, chunking, embedding, ChromaDB
│   └── chatbot.py       # retrieval + LLM answer generation, chat history
└── data/
    └── chroma/          # persistent vector store (git-ignored)
```

## Notes

- Document data persists between sessions — you only need to ingest once
- If you update a file, use `/reset` and re-ingest to refresh the index
- Longer documents take more time on first ingest (embedding is the bottleneck)
- `phi3` or `gemma` are good lighter alternatives to `llama3` if things are slow

## License

MIT
