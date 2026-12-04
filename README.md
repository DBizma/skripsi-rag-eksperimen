# eksperimen-rag

Kode eksperimen skripsi Bisma: perbandingan tiga strategi embedding (A baseline dense,
B IndoBERT, C hybrid BM25 + IndoBERT dengan RRF) pada tahap retrieval RAG.

Aturan: tanpa LangChain/LlamaIndex. Inti metode ditulis sendiri sesuai perhitungan manual
Bab 4; library hanya untuk ekstraksi PDF, memuat model, API OpenAI, Qdrant, dan NumPy.

## Isi saat ini
- `ragexp/tokenize.py`, `ragexp/bm25.py`: BM25 (Persamaan 2.3 dan 4.1)
- `ragexp/dense.py`: mean pooling (4.2), normalisasi L2, cosine, pencarian brute force
- `ragexp/rrf.py`: Reciprocal Rank Fusion (2.5)
- `ragexp/metrics.py`: Precision@K, Recall@K, Hit@K, RR/MRR
- `ragexp/stats.py`: Friedman + koreksi ties, Wilcoxon signed-rank, Holm-Bonferroni, Cohen's kappa (kesepakatan dua annotator)
- `tests/test_manual_bab4.py`: mencocokkan semua modul dengan angka Bab 4 dan dengan SciPy

## Menjalankan tes
    pip install -r requirements.txt
    python -m pytest -q tests

- `data/juknis_extracted_normalized.jsonl` + `ragexp/corpus.py`: korpus induk 92 chunk PKH Plus (47) dan
  ASPD (45) yang telah disiapkan sebelumnya, tidak diubah (SHA-256 berkas: ff1b970bcb2d0b3609c8e94db9a02adcb6a8d9aba62c765f9690ca7e0db77583).
  chunk_id induk = PKH_p11_c2 (halaman = nomor halaman berkas PDF).
- `ragexp/chunking.py` + `buat_korpus_128.py` -> `data/korpus_128.jsonl`: korpus eksperimen. Tiap induk dipecah
  agar muat 128 token IndoBERT (batas model card): potong di batas baris/kalimat, label sumber diulang di tiap
  potongan, tanpa overlap. Hasil 271 potongan (PKH 151, ASPD 120), chunk_id = PKH_p11_c2_s2, kolom `induk`
  menunjuk chunk asalnya. Dipakai sama untuk skenario A, B, dan C; ground truth nanti merujuk ke chunk_id ini.
  SHA-256: ff3657d0f6b5a1bb5ddb9e94a9aced9adbb75fe0963f43b3a5cce67bf8afd303.
- `tests/test_chunking.py`: semua potongan <= 128 token, tidak ada teks hilang atau dobel

- `ragexp/embed.py`: pemanggilan model (IndoBERT via transformers dengan mean pooling sendiri, OpenAI)
- `ragexp/pipeline.py`: skenario BM25, dense (cosine brute force), dan hybrid RRF k=60
- `tests/test_pipeline_offline.py`: uji alur dense/hybrid tanpa internet (BERT kecil berbobot acak)
- `coba_query.py`: coba satu query, tampilkan top-10 tiap skenario

## Mencoba satu query
    python coba_query.py "Apa yang terjadi dengan bantuan jika penerima PKH Plus meninggal dunia?"
    python coba_query.py "..." --openai   # skenario A, butuh OPENAI_API_KEY

## Eksperimen utama (20 query x 3 skenario)
- `data/queries.jsonl`: 20 query final (10 PKH Plus, 10 ASPD, 5 kategori).
- `data/ground_truth.jsonl`: ground truth final, 41 potongan relevan (dua annotator + adjudikasi).
- `data/kandidat_pool.json`: kandidat hasil pooling yang dinilai annotator.
- `ragexp/qdrant_index.py`: koleksi embedding_A dan embedding_B pada Qdrant (mode lokal, jarak cosine).
- `jalankan_eksperimen.py`: memeriksa SHA-256 data, membangun indeks, menjalankan 20 query pada
  skenario A, B, C (serta BM25 saja sebagai pembanding), mencocokkan Qdrant dengan brute force,
  menghitung metrik (K = 1, 3, 5, 10; MRR kedalaman 10), uji Friedman, Wilcoxon, Holm-Bonferroni,
  dan membandingkannya dengan SciPy.

      python jalankan_eksperimen.py                    # memanggil API OpenAI (OPENAI_API_KEY)
      python jalankan_eksperimen.py --vektor-tersimpan # pakai vektor A yang dibekukan, tanpa API

Keluaran di `hasil/`: `hasil_eksperimen.json` (semua angka), `skor_per_query.csv`,
`peringkat_top10.jsonl`, dan vektor A yang dibekukan (`vektor_A_korpus.npy`, `vektor_A_query.npy`,
dibuat 4 Des 2026). API OpenAI tidak sepenuhnya deterministik, jadi hasil resmi memakai vektor A
yang dibekukan; `hasil_jalan_ulang_api.json` adalah pemanggilan API kedua untuk melihat seberapa
besar hasil bergeser.
