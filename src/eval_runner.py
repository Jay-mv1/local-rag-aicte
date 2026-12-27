import argparse
import csv
import json
from pathlib import Path
import numpy as np
from rag_cli import ask_local


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--model", type=str, default="phi4-mini")
    parser.add_argument("--out", type=str, default="eval/ablation_topk4.csv")
    args = parser.parse_args()

    vecs = np.load("data/index.npz")["vecs"]
    chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
    questions = json.loads(Path("eval/questions_25.json").read_text(encoding="utf-8"))

    out_path = Path(args.out)
    out_path.parent.mkdir(exist_ok=True)

    rows = []
    for item in questions:
        print(f"[{item['id']}/25] ({item['type']}) {item['question']}")
        res = ask_local(item["question"], chunks, vecs, model=args.model, top_k=args.top_k)
        pages = [s["page"] for s in res["sources"]]
        rows.append({
            "id": item["id"],
            "type": item["type"],
            "top_k": args.top_k,
            "latency_sec": res["latency_sec"],
            "pages": pages,
            "question": item["question"],
            "answer": res["answer"].replace("\n", " "),
            "manual_score": "",        # Fill 1 (correct/abstained) or 0
            "hallucinated": "",        # Fill Yes / No
        })

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()