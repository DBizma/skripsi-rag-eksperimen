"""Coba satu query pada korpus 271 potongan (128 token) dan tampilkan top-10 tiap skenario.

    python coba_query.py "teks query"            # BM25 + IndoBERT (B) + hybrid (C)
    python coba_query.py "teks query" --openai   # tambah skenario A (butuh OPENAI_API_KEY)
"""
import os
import sys

from ragexp.corpus import load_chunks
from ragexp.embed import OpenAIEmbedder, TransformerEmbedder
from ragexp.pipeline import Retriever

DATA = os.path.join(os.path.dirname(__file__), "data", "korpus_128.jsonl")


def show(name, ranked):
    print(f"\n{name}")
    for i, d in enumerate(ranked, start=1):
        print(f"  {i:2d}. {d}")


def main():
    query = sys.argv[1]
    chunks = load_chunks(DATA)
    b = Retriever(chunks, embedder=TransformerEmbedder())
    show("BM25", b.sparse(query))
    show("B  IndoBERT", b.dense(query))
    show("C  Hybrid RRF (BM25 + IndoBERT)", b.hybrid(query))
    if "--openai" in sys.argv:
        show("A  OpenAI", Retriever(chunks, embedder=OpenAIEmbedder()).dense(query))


if __name__ == "__main__":
    main()
