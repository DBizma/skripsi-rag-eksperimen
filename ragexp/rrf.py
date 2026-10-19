def rrf(rankings, k=60, top_k=10):
    """Reciprocal Rank Fusion (Persamaan 2.5).

    rankings: daftar peringkat, tiap peringkat adalah list chunk ID terurut dari yang terbaik.
    Chunk yang tidak muncul di suatu daftar tidak mendapat kontribusi dari daftar itu.
    """
    scores = {}
    for ranking in rankings:
        for rank, d in enumerate(ranking, start=1):
            scores[d] = scores.get(d, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores, key=lambda d: -scores[d])
    return fused[:top_k], scores
