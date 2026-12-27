# Local RAG — AICTE AI&DS Syllabus Q&A

Offline, privacy-first Retrieval-Augmented Generation (RAG) CLI built for the AICTE CS / AI&DS model curriculum using **Ollama** with a `<4B` parameter model (`phi4-mini`, 3.8B) and `nomic-embed-text` embeddings.

## Setup (< 10 Minutes)

1. **Install Ollama** and pull the local models:
   ```powershell
   ollama pull nomic-embed-text
   ollama pull phi4-mini