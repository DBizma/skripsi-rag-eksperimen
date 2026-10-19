import math
from collections import Counter

from .tokenize import tokenize


class BM25:
    """Okapi BM25 (Persamaan 2.3) dengan IDF varian positif (Persamaan 4.1)."""

    def __init__(self, docs, k1=1.2, b=0.75, tokenizer=tokenize):
        self.k1, self.b, self.tokenizer = k1, b, tokenizer
        self.ids = [d_id for d_id, _ in docs]
        self.tf = [Counter(tokenizer(text)) for _, text in docs]
        self.lengths = [sum(c.values()) for c in self.tf]
        self.N = len(docs)
        self.avgdl = sum(self.lengths) / self.N
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.df = df

    def idf(self, term):
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def score(self, query):
        """Skor BM25 setiap dokumen terhadap query, dikembalikan sebagai dict id -> skor."""
        terms = list(dict.fromkeys(self.tokenizer(query)))
        scores = {}
        for d_id, tf, dl in zip(self.ids, self.tf, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self.idf(t) * f * (self.k1 + 1) / (f + norm)
            scores[d_id] = s
        return scores

    def search(self, query, top_k=10):
        scores = self.score(query)
        return sorted(scores, key=lambda d: -scores[d])[:top_k]
