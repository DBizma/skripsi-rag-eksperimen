"""Uji statistik versi revisi (Desember 2026) atas skor RESMI hasil/skor_per_query.csv.

Perubahan dari jalankan_eksperimen.py (atas masukan pembimbing, ditetapkan SETELAH eksperimen pertama):
1. BM25 murni menjadi skenario D (4 skenario: A, B, C, D).
2. Metrik utama (konfirmatori) = MRR (RR per query); metrik lain eksploratif.
3. Post-hoc Wilcoxon signed-rank EKSAK (ragexp.stats.wilcoxon_eksak), Holm-Bonferroni m = 6 pasangan.
Retrieval TIDAK dijalankan ulang: skor per query dibaca dari berkas hasil resmi.

Pakai:  python uji_statistik_v2.py   -> hasil/uji_statistik_v2.json dan hasil/uji_statistik_v2.csv
"""
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats as sps

from ragexp.stats import friedman, holm, wilcoxon, wilcoxon_eksak

DIR = Path(__file__).resolve().parent
SKOR = DIR / "hasil" / "skor_per_query.csv"
NAMA = {"A": "A", "B": "B", "C": "C", "BM25": "D"}
METRIK = ["RR", "P@1", "R@1", "Hit@1", "P@3", "R@3", "Hit@3", "P@5", "R@5", "Hit@5", "P@10", "R@10", "Hit@10"]

baris = list(csv.DictReader(open(SKOR, encoding="utf-8")))
qids = sorted({b["query_id"] for b in baris})
skor = {NAMA[s]: {m: np.array([float(next(b[m] for b in baris if b["skenario"] == s and b["query_id"] == q))
                               for q in qids]) for m in METRIK} for s in NAMA}
urut = ["A", "B", "C", "D"]

hasil = {"sumber": str(SKOR.relative_to(DIR)),
         "sha256_sumber": hashlib.sha256(SKOR.read_bytes()).hexdigest(),
         "n_query": len(qids), "skenario": {"A": "OpenAI text-embedding-3-small", "B": "all-indobert-base-v4",
                                             "C": "hybrid BM25 + B (RRF k=60)", "D": "BM25 murni"},
         "metrik_utama": "RR (MRR)", "alpha": 0.05, "rata2": {}, "uji": {}}
for s in urut:
    hasil["rata2"][s] = {m: float(skor[s][m].mean()) for m in METRIK}

rows = []
for m in METRIK:
    f = friedman(*[skor[s][m] for s in urut])
    f_scipy = sps.friedmanchisquare(*[skor[s][m] for s in urut]).pvalue
    pas = {}
    for a, b in combinations(urut, 2):
        # selisih = skenario kanan - skenario kiri, ditulis "kanan-kiri" seperti hasil resmi
        e = wilcoxon_eksak(skor[a][m], skor[b][m])
        nrm = wilcoxon(skor[a][m], skor[b][m])
        pas[f"{b}-{a}"] = {"selisih_rata2": float((skor[b][m] - skor[a][m]).mean()), "m": e["m"],
                           "W+": e["W+"], "W-": e["W-"], "W": e["W"], "p_eksak": e["p"], "p_normal": nrm["p"]}
    h = holm({k: v["p_eksak"] for k, v in pas.items()})
    for k in pas:
        pas[k]["batas_holm"] = h[k]["limit"]
        pas[k]["tolak_H0"] = bool(f["p"] < 0.05 and h[k]["reject_H0"])
    hasil["uji"][m] = {"friedman": {"chi2_ties": f["chi2_ties"], "p": f["p"], "p_scipy": float(f_scipy),
                                    "rank_sums": f["rank_sums"], "signifikan": bool(f["p"] < 0.05)},
                       "posthoc": pas}
    for k, v in pas.items():
        rows.append([m, k, round(v["selisih_rata2"], 4), v["m"], v["W"], round(v["p_eksak"], 4),
                     round(v["p_normal"], 4), round(v["batas_holm"], 4), int(v["tolak_H0"])])

(DIR / "hasil" / "uji_statistik_v2.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
with open(DIR / "hasil" / "uji_statistik_v2.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["metrik", "pasangan", "selisih_rata2", "m", "W", "p_eksak", "p_normal", "batas_holm", "signifikan"])
    w.writerows(rows)
for m in ("RR", "P@5", "R@5", "Hit@5"):
    f = hasil["uji"][m]["friedman"]
    print(m, "Friedman chi2", round(f["chi2_ties"], 4), "p", round(f["p"], 4),
          "| signifikan:", [k for k, v in hasil["uji"][m]["posthoc"].items() if v["tolak_H0"]])
