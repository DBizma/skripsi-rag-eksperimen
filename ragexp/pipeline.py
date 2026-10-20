"""Tiga skenario retrieval di atas korpus chunk. Pencarian dense memakai cosine brute force
(ragexp.dense.cosine_search); indeks Qdrant menyusul dan hasilnya dicocokkan dengan fungsi ini."""
from .bm25 import BM25
from .dense import cosine_search
from .rrf import rrf


class Retriever:
    def __init__(self, chunks, embedder=None, depth=10):
        self.ids = [c["chunk_id"] for c in chunks]
        self.bm25 = BM25([(c["chunk_id"], c["teks"]) for c in chunks])
        self.embedder, self.depth = embedder, depth
        self.matrix = embedder.encode([c["teks"] for c in chunks]) if embedder else None

    def sparse(self, query):
        return self.bm25.search(query, self.depth)

    def dense(self, query):
        q = self.embedder.encode([query])[0]
        return cosine_search(q, self.ids, self.matrix, self.depth)[0]

    def hybrid(self, query, k=60):
        """Skenario C: RRF dari peringkat BM25 dan peringkat dense, masing-masing sedalam depth."""
        return rrf([self.sparse(query), self.dense(query)], k=k, top_k=self.depth)[0]
