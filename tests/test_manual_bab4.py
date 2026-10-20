"""Mencocokkan kode dengan angka perhitungan manual Bab 4 dan dengan SciPy."""
import numpy as np
import pytest
from scipy import stats as sps

from ragexp.bm25 import BM25
from ragexp.dense import cosine, mean_pooling
from ragexp.metrics import evaluate_query, mean, reciprocal_rank
from ragexp.rrf import rrf
from ragexp.stats import cohen_kappa, friedman, holm, wilcoxon

QUERY = ("Bagaimana prosedur pengesahan buku tabungan apabila penerima manfaat lansia "
         "PKH Plus tidak mampu membubuhkan tanda tangan?")
DOCS = [
    ("d1", "Dalam hal lansia tidak bisa menandatangani buku tabungan dapat di ganti dengan cap jari."),
    ("d2", "Dalam hal penerima manfaat meninggal dunia, buku tabungan tidak dapat diberikan kepada "
           "keluarga/salah satu ahli waris. Rekening penerima manfaat ditutup dan buku tabungan "
           "dikembalikan/ditarik oleh Bank Jatim."),
    ("d3", "Penerima manfaat wajib membawa dokumen asli, meliputi e-KTP dan Kartu Keluarga. Apabila "
           "tidak terpenuhi dapat menunjukkan surat keterangan dari kantor desa/kelurahan mengetahui Camat."),
    ("d4", "Apabila tidak dapat dipenuhi, penyaluran buku tabungan diberikan kepada seseorang yang "
           "dikuasakan dengan membawa surat kuasa bermaterai, kecuali Pendamping Sosial, petugas Bank "
           "Jatim, dan Aparat Pemerintah."),
    ("d5", "Besaran nominal bantuan sosial PKH Plus yang diberikan kepada penerima manfaat untuk tahun "
           "anggaran 2026 sebesar Rp 2.000.000 per orang."),
]


def test_bm25_tabel_4_3():
    bm = BM25(DOCS)
    assert bm.lengths == [14, 29, 25, 26, 20]
    assert bm.avgdl == pytest.approx(22.8)
    assert bm.idf("lansia") == pytest.approx(1.3863, abs=1e-4)
    s = bm.score(QUERY)
    expected = {"d1": 3.2680, "d2": 3.0127, "d3": 2.1560, "d4": 2.1195, "d5": 4.0543}
    for d, v in expected.items():
        assert s[d] == pytest.approx(v, abs=1e-4)
    assert bm.search(QUERY) == ["d5", "d1", "d2", "d3", "d4"]


def test_mean_pooling_tabel_4_4():
    h = [[0.30, 0.90, 0.00, 0.10], [0.50, 0.60, 0.20, 0.30], [0.40, 0.60, 0.10, 0.20], [0.90, 0.10, 0.80, 0.70]]
    v = mean_pooling(h, [1, 1, 1, 0])
    assert np.allclose(v, [0.40, 0.70, 0.10, 0.20])


def test_cosine_dan_rrf_tabel_4_6_4_7():
    q = [0.40, 0.70, 0.10, 0.20]
    vecs = {"d1": [0.50, 0.60, 0.20, 0.10], "d2": [0.30, 0.40, 0.70, 0.10], "d3": [0.20, 0.30, 0.10, 0.80],
            "d4": [0.60, 0.30, 0.50, 0.20], "d5": [0.10, 0.20, 0.30, 0.60]}
    cos = {d: cosine(q, v) for d, v in vecs.items()}
    assert cos["d1"] == pytest.approx(0.9710, abs=1e-4)
    dense_rank = sorted(cos, key=lambda d: -cos[d])
    assert dense_rank == ["d1", "d4", "d2", "d3", "d5"]
    fused, scores = rrf([["d5", "d1", "d2", "d3", "d4"], dense_rank])
    assert fused == ["d1", "d5", "d2", "d4", "d3"]
    assert scores["d1"] == pytest.approx(0.032522, abs=1e-6)


def test_metrik_tabel_4_8_4_9():
    m = evaluate_query(["d2", "d1", "d4", "d5", "d3"], ["d1"], ks=(1, 3))
    assert (m["P@1"], m["R@1"], m["Hit@1"]) == (0, 0, 0)
    assert m["P@3"] == pytest.approx(1 / 3) and m["R@3"] == 1 and m["RR"] == 0.5
    assert reciprocal_rank(["x"] * 10 + ["d1"], ["d1"]) == 0.0
    assert mean([0.5, 0.25, 0]) == pytest.approx(0.25)


A = [0.5, 0.25, 1, 0.333, 0, 0.5, 0.2, 1, 0.333, 0.5]
B = [1, 0.5, 1, 1, 0.333, 1, 0.5, 1, 0.5, 1]
C = [1, 1, 1, 1, 0.5, 0.5, 1, 1, 1, 1]


def test_friedman_bab_4_4_6():
    r = friedman(A, B, C)
    assert r["rank_sums"] == [27.5, 17.5, 15.0]
    assert r["chi2"] == pytest.approx(8.75) and r["chi2_ties"] == pytest.approx(12.5)
    ref = sps.friedmanchisquare(A, B, C)
    assert r["chi2_ties"] == pytest.approx(ref.statistic) and r["p"] == pytest.approx(ref.pvalue)


@pytest.mark.parametrize("x,y,p", [(A, B, 0.0138), (A, C, 0.0213), (B, C, 0.3222)])
def test_wilcoxon_tabel_4_12(x, y, p):
    r = wilcoxon(x, y)
    ref = sps.wilcoxon(y, x, zero_method="wilcox", correction=True, method="approx")
    assert r["p"] == pytest.approx(p, abs=1e-4)
    assert r["p"] == pytest.approx(ref.pvalue)


def test_holm_tabel_4_12():
    h = holm({"B-A": 0.0138, "C-A": 0.0213, "C-B": 0.3222})
    assert h["B-A"]["reject_H0"] and h["C-A"]["reject_H0"] and not h["C-B"]["reject_H0"]


def test_korpus_juknis():
    import os
    from ragexp.corpus import load_chunks
    path = os.path.join(os.path.dirname(__file__), "..", "data", "juknis_extracted_normalized.jsonl")
    chunks = load_chunks(path)
    assert len(chunks) == 92
    assert sum(c["chunk_id"].startswith("PKH_") for c in chunks) == 47
    assert any("cap jari" in c["teks"] for c in chunks if c["chunk_id"] == "PKH_p11_c2")


def test_cohen_kappa_bab_4_5_3():
    # 40 pasangan: sama-sama relevan 8, sama-sama tidak 28, berbeda 2 + 2
    a = [1] * 8 + [0] * 28 + [1] * 2 + [0] * 2
    b = [1] * 8 + [0] * 28 + [0] * 2 + [1] * 2
    r = cohen_kappa(a, b)
    assert r["po"] == pytest.approx(0.9) and r["pe"] == pytest.approx(0.625)
    assert r["kappa"] == pytest.approx(0.7333, abs=1e-4)
