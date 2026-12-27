import json
import time
import urllib.request
from pathlib import Path
import numpy as np
import pypdf

OLLAMA_URL = "http://localhost:11434/api"


def load_pages(pdf_path: str):
    reader = pypdf.PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages


def chunk_pages(pages, chunk_size=700, overlap=120):
    chunks = []
    for p in pages:
        txt = p["text"]
        start = 0
        while start < len(txt):
            end = start + chunk_size
            chunks.append({"page": p["page"], "text": txt[start:end]})
            start += max(1, chunk_size - overlap)
    return chunks


def embed(texts, model="nomic-embed-text", batch_size=16):
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        req = urllib.request.Request(
            f"{OLLAMA_URL}/embed",
            data=json.dumps({"model": model, "input": batch}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            vectors.extend(json.loads(resp.read())["embeddings"])
        print(f"Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks")
    arr = np.array(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr


def ask_local(question, chunks, chunk_vecs, model="phi4-mini", top_k=4):
    t0 = time.perf_counter()
    q_vec = embed([question])[0]
    scores = chunk_vecs @ q_vec
    top_idx = np.argsort(scores)[-top_k:][::-1]

    context_blocks = []
    sources = []
    for idx in top_idx:
        c = chunks[idx]
        sources.append({"page": c["page"], "score": round(float(scores[idx]), 3)})
        context_blocks.append(f"[Page {c['page']}] {c['text'][:900]}")

    prompt = (
        "Answer ONLY using the provided syllabus excerpts. If the answer is missing, say "
        "'Not found in the provided document.' Cite page numbers inline.\n\n"
        f"Context:\n" + "\n---\n".join(context_blocks) + f"\n\nQuestion: {question}"
    )

    req = urllib.request.Request(
        f"{OLLAMA_URL}/generate",
        data=json.dumps({"model": model, "prompt": prompt, "stream": False, "options": {"num_predict": 250}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        answer = json.loads(resp.read())["response"].strip()

    return {
        "answer": answer,
        "sources": sources,
        "latency_sec": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    index_path = Path("data/index.npz")
    chunks_path = Path("data/chunks.json")

    if index_path.exists() and chunks_path.exists():
        print("Loading cached index...")
        vecs = np.load(index_path)["vecs"]
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    else:
        pdf = Path("data/aicte_cs_aids.pdf")
        pages = load_pages(str(pdf))
        chunks = chunk_pages(pages)
        vecs = embed([c["text"] for c in chunks])
        np.savez_compressed(index_path, vecs=vecs)
        chunks_path.write_text(json.dumps(chunks), encoding="utf-8")
        print("Saved index to data/index.npz")

    res = ask_local("What are the core AI/DS courses?", chunks, vecs)
    print(json.dumps(res, indent=2))