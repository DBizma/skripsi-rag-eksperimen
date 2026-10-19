# skripsi-rag-eksperimen

Kode eksperimen skripsi Bisma Adika Kusuma Putra (Teknik Informatika FILKOM UB): perbandingan tiga strategi embedding (A baseline dense,
B IndoBERT, C hybrid BM25 + IndoBERT dengan RRF) pada tahap retrieval RAG.

Aturan: tanpa LangChain/LlamaIndex. Inti metode ditulis sendiri sesuai perhitungan manual
Bab 4; library hanya untuk ekstraksi PDF, memuat model, API OpenAI, Qdrant, dan NumPy.

## Isi saat ini
- `ragexp/tokenize.py`, `ragexp/bm25.py`: BM25 (Persamaan 2.3 dan 4.1)
- `ragexp/dense.py`: mean pooling (4.2), normalisasi L2, cosine, pencarian brute force
- `ragexp/rrf.py`: Reciprocal Rank Fusion (2.5)
- `ragexp/metrics.py`: Precision@K, Recall@K, Hit@K, RR/MRR
- `ragexp/stats.py`: Friedman + koreksi ties, Wilcoxon signed-rank, Holm-Bonferroni
- `tests/test_manual_bab4.py`: mencocokkan semua modul dengan angka Bab 4 dan dengan SciPy

## Menjalankan tes
    pip install -r requirements.txt
    python -m pytest -q tests

- `data/juknis_extracted_normalized.jsonl` + `ragexp/corpus.py`: korpus 92 chunk PKH Plus (47) dan
  ASPD (45) yang telah disiapkan sebelumnya, dipakai apa adanya (SHA-256 berkas: ff1b970bcb2d0b3609c8e94db9a02adcb6a8d9aba62c765f9690ca7e0db77583).
  chunk_id = PKH_p11_c2 (halaman = nomor halaman berkas PDF).

## Belum dibuat
- Pemanggilan model (OpenAI, IndoBERT via transformers), indexing Qdrant, runner 20 query
