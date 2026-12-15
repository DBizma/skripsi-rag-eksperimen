"""Eksperimen utama: 20 query x 3 skenario (A, B, C), metrik, dan uji statistik (Subbab 4.5.4).

Prosedur (mengikuti langkah 1 dan 3-7 Subbab 4.5.4; langkah 2, anotasi ground truth, sudah selesai):
  1. Periksa SHA-256 korpus, query, dan ground truth, lalu muat 271 potongan.
  3. Bangun indeks BM25, koleksi embedding_A dan embedding_B pada Qdrant; catat waktunya.
  4. Jalankan 20 query pada setiap skenario, simpan 10 teratas beserta skor dan peringkat.
     Hasil Qdrant dicocokkan dengan pencarian brute force (cosine_search).
  5. Hitung P@K, R@K, Hit@K (K = 1, 3, 5, 10) dan RR per query, lalu rata-ratanya.
  6. Uji Friedman setiap metrik, lalu Wilcoxon + Holm-Bonferroni bila Friedman signifikan.
  7. Kelompokkan per kategori dan catat query dengan skor rendah.
Potongan di 10 teratas yang tidak ada di kandidat pooling dilaporkan (perlu anotasi susulan).

    python jalankan_eksperimen.py                    # butuh OPENAI_API_KEY dan model IndoBERT
    python jalankan_eksperimen.py --vektor-tersimpan # pakai vektor A yang sudah disimpan (tanpa API)
    python jalankan_eksperimen.py --folder-hasil hasil_laptop   # ukur ulang waktu tanpa menimpa hasil/
Keluaran di folder hasil/ (atau folder --folder-hasil). Vektor A yang dibekukan selalu dibaca dari hasil/.
"""
import argparse
import csv
import datetime
import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from ragexp.bm25 import BM25
from ragexp.corpus import load_chunks
from ragexp.dense import cosine_search
from ragexp.embed import INDOBERT, OPENAI, OpenAIEmbedder, TransformerEmbedder
from ragexp.metrics import evaluate_query, mean
from ragexp.qdrant_index import QdrantIndex
from ragexp.rrf import rrf
from ragexp.stats import friedman, holm, wilcoxon

ROOT = Path(__file__).resolve().parent
DATA, BEKU = ROOT / "data", ROOT / "hasil"
SHA256 = {
    "korpus_128.jsonl": "ff3657d0f6b5a1bb5ddb9e94a9aced9adbb75fe0963f43b3a5cce67bf8afd303",
    "queries.jsonl": "cf8d80abe3e277519f3d512e73d3dcd8382d938cbf2704d374625059a75e6eb2",
    "ground_truth.jsonl": "b19e21203fa349d7f90b1ff83e168805027cffbefb2b3e9f7da5d2b777c8a4ba",
}
KS, DEPTH, RRF_K, ALPHA = (1, 3, 5, 10), 10, 60, 0.05
SKENARIO = ("A", "B", "C")
PASANGAN = (("B", "A"), ("C", "B"), ("C", "A"))  # selisih = kiri - kanan
METRIK_UTAMA = ("P@5", "R@5", "Hit@5", "RR")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def versi(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "-"


def uji_statistik(per_query, metrik):
    """Friedman pada satu metrik; post-hoc Wilcoxon + Holm untuk tiga pasangan."""
    kol = {s: [per_query[s][q][metrik] for q in sorted(per_query[s])] for s in SKENARIO}
    fr = friedman(kol["A"], kol["B"], kol["C"])
    fr["signifikan"] = fr["p"] < ALPHA
    wil, pv = {}, {}
    for kiri, kanan in PASANGAN:
        nama = f"{kiri}-{kanan}"
        w = wilcoxon(kol[kanan], kol[kiri])  # d = kiri - kanan
        d = np.array(kol[kiri]) - np.array(kol[kanan])
        w["selisih_rata2"] = float(d.mean())
        w["selisih_nol"] = int((d == 0).sum())
        wil[nama], pv[nama] = w, w["p"]
    for nama, h in holm(pv, ALPHA).items():
        wil[nama].update(batas_holm=h["limit"], tolak_H0=h["reject_H0"])
    return {"friedman": fr, "wilcoxon": wil, "posthoc_dijalankan": fr["signifikan"]}


def bandingkan_scipy(per_query, metrik):
    """Pembanding: SciPy (bukan dipakai untuk keputusan)."""
    from scipy import stats as ss
    kol = {s: [per_query[s][q][metrik] for q in sorted(per_query[s])] for s in SKENARIO}
    out = {}
    try:
        out["friedman_p"] = float(ss.friedmanchisquare(kol["A"], kol["B"], kol["C"]).pvalue)
    except ValueError as e:
        out["friedman_p"] = str(e)
    for kiri, kanan in PASANGAN:
        try:
            r = ss.wilcoxon(kol[kiri], kol[kanan], zero_method="wilcox", correction=True, method="approx")
            out[f"wilcoxon_{kiri}-{kanan}_p"] = float(r.pvalue)
        except ValueError as e:
            out[f"wilcoxon_{kiri}-{kanan}_p"] = str(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vektor-tersimpan", action="store_true",
                    help="muat vektor skenario A dari hasil/ (tanpa memanggil API OpenAI)")
    ap.add_argument("--folder-hasil", default="hasil", help="folder keluaran (default hasil/)")
    args = ap.parse_args()
    OUT = ROOT / args.folder_hasil
    OUT.mkdir(exist_ok=True)
    mulai = datetime.datetime.now().astimezone()

    # Langkah 1: integritas data
    hashes = {}
    for nama, harap in SHA256.items():
        hashes[nama] = sha256(DATA / nama)
        assert hashes[nama] == harap, f"SHA-256 {nama} tidak cocok: {hashes[nama]}"
    chunks = load_chunks(DATA / "korpus_128.jsonl")
    queries = read_jsonl(DATA / "queries.jsonl")
    gt = {r["query_id"]: r["relevan"] for r in read_jsonl(DATA / "ground_truth.jsonl")}
    pool = json.loads((DATA / "kandidat_pool.json").read_text(encoding="utf-8"))
    ids = [c["chunk_id"] for c in chunks]
    teks = [c["teks"] for c in chunks]
    assert len(chunks) == 271 and len(queries) == 20 and set(gt) == {q["query_id"] for q in queries}
    assert all(set(v) <= set(ids) and v for v in gt.values())
    print(f"Data cocok: {len(chunks)} potongan, {len(queries)} query, {sum(map(len, gt.values()))} chunk relevan")

    # Langkah 3: indeks
    waktu = {}
    t0 = time.perf_counter()
    bm25 = BM25([(c["chunk_id"], c["teks"]) for c in chunks], k1=1.2, b=0.75)
    waktu["bangun_BM25"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    emb_b = TransformerEmbedder(max_length=128)
    mat_b = emb_b.encode(teks)
    waktu["embedding_korpus_B"] = time.perf_counter() - t0

    fa = (BEKU if args.vektor_tersimpan else OUT) / "vektor_A_korpus.npy"
    fq = (BEKU if args.vektor_tersimpan else OUT) / "vektor_A_query.npy"
    if args.vektor_tersimpan:
        mat_a, qvec_a = np.load(fa), np.load(fq)
        waktu["embedding_korpus_A"] = None
        emb_a = None
    else:
        emb_a = OpenAIEmbedder()
        t0 = time.perf_counter()
        mat_a = emb_a.encode(teks)
        waktu["embedding_korpus_A"] = time.perf_counter() - t0
        qvec_a = None

    qd = QdrantIndex(str(OUT / "qdrant"))
    for nama, mat in (("embedding_A", mat_a), ("embedding_B", mat_b)):
        t0 = time.perf_counter()
        n = qd.build(nama, ids, mat)
        waktu[f"upsert_{nama}"] = time.perf_counter() - t0
        assert n == 271

    # Langkah 4: retrieval
    run = {s: {} for s in SKENARIO + ("BM25",)}
    tq = {s: [] for s in SKENARIO + ("BM25",)}
    cocok_bruteforce = {"embedding_A": 0, "embedding_B": 0}
    qvec_a_list = []
    for i, q in enumerate(queries):
        qid, text = q["query_id"], q["query"]
        # A: embedding query (API) + pencarian Qdrant
        t0 = time.perf_counter()
        va = qvec_a[i] if qvec_a is not None else emb_a.encode([text])[0]
        a_ids, a_sc = qd.search("embedding_A", va, DEPTH)
        tq["A"].append(time.perf_counter() - t0)
        qvec_a_list.append(va)
        # B: embedding query (IndoBERT lokal) + pencarian Qdrant
        t0 = time.perf_counter()
        vb = emb_b.encode([text])[0]
        b_ids, b_sc = qd.search("embedding_B", vb, DEPTH)
        tq["B"].append(time.perf_counter() - t0)
        # BM25 (komponen sparse skenario C)
        t0 = time.perf_counter()
        sc = bm25.score(text)
        s_ids = sorted(sc, key=lambda d: -sc[d])[:DEPTH]
        tq["BM25"].append(time.perf_counter() - t0)
        # C: RRF dari peringkat BM25 dan peringkat B
        t0 = time.perf_counter()
        c_ids, c_all = rrf([s_ids, b_ids], k=RRF_K, top_k=DEPTH)
        tq["C"].append(tq["B"][-1] + tq["BM25"][-1] + time.perf_counter() - t0)

        for nama, v, mat, got in (("embedding_A", va, mat_a, a_ids), ("embedding_B", vb, mat_b, b_ids)):
            if cosine_search(v, ids, mat, DEPTH)[0] == got:
                cocok_bruteforce[nama] += 1
        run["A"][qid] = list(zip(a_ids, a_sc))
        run["B"][qid] = list(zip(b_ids, b_sc))
        run["BM25"][qid] = [(d, sc[d]) for d in s_ids]
        run["C"][qid] = [(d, c_all[d]) for d in c_ids]
    if not args.vektor_tersimpan:
        np.save(fa, np.asarray(mat_a, dtype=np.float32))
        np.save(fq, np.asarray(qvec_a_list, dtype=np.float32))
    ukuran = {"A": qd.size_mb("embedding_A"), "B": qd.size_mb("embedding_B")}
    qd.close()

    # Potongan di luar kandidat pooling (perlu anotasi susulan bila ada)
    luar_pool = []
    for s in SKENARIO:
        for qid, rows in run[s].items():
            for rank, (d, _) in enumerate(rows, 1):
                awalan = qid.split("_")[0] + "_"
                if d.startswith(awalan) and d not in pool[qid]["pool"]:
                    luar_pool.append({"skenario": s, "query_id": qid, "peringkat": rank, "chunk_id": d})

    # Langkah 5: metrik
    per_query = {s: {} for s in SKENARIO + ("BM25",)}
    for s in per_query:
        for q in queries:
            ranked = [d for d, _ in run[s][q["query_id"]]]
            per_query[s][q["query_id"]] = evaluate_query(ranked, gt[q["query_id"]], KS)
    nama_metrik = list(next(iter(per_query["A"].values())))
    rata2 = {s: {m: mean(v[m] for v in per_query[s].values()) for m in nama_metrik} for s in per_query}

    # Langkah 6: uji statistik (K = 5 utama; K = 1, 3, 10 pendukung)
    uji = {}
    for m in nama_metrik:
        uji[m] = uji_statistik(per_query, m)
        uji[m]["scipy"] = bandingkan_scipy(per_query, m)

    # Langkah 7: per kategori dan query skor rendah
    kategori = {}
    for q in queries:
        kategori.setdefault(q["kategori"], []).append(q["query_id"])
    per_kategori = {k: {s: {m: mean(per_query[s][qid][m] for qid in qs) for m in METRIK_UTAMA}
                        for s in per_query} for k, qs in kategori.items()}
    rendah = [{"query_id": qid, "skenario": s, "RR": per_query[s][qid]["RR"], "R@5": per_query[s][qid]["R@5"]}
              for s in SKENARIO for qid in per_query[s] if per_query[s][qid]["R@5"] == 0]

    def ms(xs):
        return 1000 * sum(xs) / len(xs)

    komputasi = {
        "A": {"bangun_indeks_detik": (waktu["embedding_korpus_A"] or 0) + waktu["upsert_embedding_A"],
              "rata2_per_query_ms": ms(tq["A"]), "ukuran_MB": ukuran["A"]},
        "B": {"bangun_indeks_detik": waktu["embedding_korpus_B"] + waktu["upsert_embedding_B"],
              "rata2_per_query_ms": ms(tq["B"]), "ukuran_MB": ukuran["B"]},
        "C": {"bangun_indeks_detik": waktu["embedding_korpus_B"] + waktu["upsert_embedding_B"] + waktu["bangun_BM25"],
              "rata2_per_query_ms": ms(tq["C"]), "ukuran_MB": ukuran["B"]},
        "BM25": {"bangun_indeks_detik": waktu["bangun_BM25"], "rata2_per_query_ms": ms(tq["BM25"])},
    }

    hasil = {
        "status": "RESMI: ground truth final hasil anotasi dua annotator + adjudikasi",
        "waktu_jalan": mulai.isoformat(timespec="seconds"),
        "vektor_A_dari_berkas": args.vektor_tersimpan,
        "model": {"A": OPENAI, "B": INDOBERT, "B_max_length": 128, "BM25": {"k1": 1.2, "b": 0.75},
                  "RRF_k": RRF_K, "kedalaman": DEPTH, "K": KS, "alpha": ALPHA},
        "lingkungan": {"python": platform.python_version(), "os": platform.platform(),
                       "prosesor": platform.processor() or platform.machine(),
                       **{p: versi(p) for p in ("numpy", "torch", "transformers", "openai", "qdrant-client", "scipy")}},
        "sha256": hashes,
        "qdrant_sama_dengan_bruteforce": cocok_bruteforce,
        "luar_pool": luar_pool,
        "waktu_detik": waktu,
        "komputasi": komputasi,
        "rata2": rata2,
        "per_kategori": per_kategori,
        "uji": uji,
        "query_skor_rendah": rendah,
        "per_query": per_query,
    }
    (OUT / "hasil_eksperimen.json").write_text(json.dumps(hasil, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "peringkat_top10.jsonl", "w", encoding="utf-8") as f:
        for s in SKENARIO + ("BM25",):
            for q in queries:
                rows = run[s][q["query_id"]]
                rel = set(gt[q["query_id"]])
                f.write(json.dumps({"skenario": s, "query_id": q["query_id"],
                                    "peringkat": [{"rank": r, "chunk_id": d, "skor": round(float(x), 6),
                                                   "relevan": int(d in rel)} for r, (d, x) in enumerate(rows, 1)]},
                                   ensure_ascii=False) + "\n")
    with open(OUT / "skor_per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["skenario", "query_id", "kategori"] + nama_metrik)
        for s in SKENARIO + ("BM25",):
            for q in queries:
                w.writerow([s, q["query_id"], q["kategori"]] + [round(per_query[s][q["query_id"]][m], 6) for m in nama_metrik])

    # Ringkasan layar
    print(f"Qdrant = brute force: {cocok_bruteforce}; di luar pool: {len(luar_pool)}")
    print(f"{'':6}" + "".join(f"{m:>8}" for m in METRIK_UTAMA))
    for s in SKENARIO + ("BM25",):
        print(f"{s:6}" + "".join(f"{rata2[s][m]:8.4f}" for m in METRIK_UTAMA))
    for m in METRIK_UTAMA:
        fr = uji[m]["friedman"]
        print(f"Friedman {m}: chi2={fr['chi2_ties']:.4f} p={fr['p']:.4f}" +
              "".join(f" | {k}: d={v['selisih_rata2']:+.4f} p={v['p']:.4f} {'tolak' if v['tolak_H0'] else '-'}"
                      for k, v in uji[m]["wilcoxon"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
