"""Uji wilcoxon_eksak: cocok dengan SciPy (tanpa ties) dan dengan contoh Subbab 3.9."""
import numpy as np
from scipy import stats as sps

from ragexp.stats import wilcoxon_eksak


def test_cocok_scipy_tanpa_ties():
    rng = np.random.default_rng(0)
    for m in (5, 8, 12, 15):
        x = rng.normal(size=m)
        y = x + rng.normal(size=m) + 0.3
        p_kita = wilcoxon_eksak(x, y)["p"]
        p_scipy = sps.wilcoxon(y - x, method="exact").pvalue
        assert abs(p_kita - p_scipy) < 1e-12


def test_tujuh_selisih_searah():
    # m = 7 selisih searah: p eksak dua sisi = 2 / 2^7 = 0,015625
    x = np.zeros(7)
    y = np.arange(1, 8) / 10
    h = wilcoxon_eksak(x, y)
    assert h["W"] == 0 and h["m"] == 7
    assert abs(h["p"] - 2 / 2 ** 7) < 1e-12


def test_selisih_nol_dikeluarkan():
    h = wilcoxon_eksak([0.5, 0.5, 1.0], [0.5, 1.0, 0.0])
    assert h["m"] == 2


def test_tabel_4_12_eksak():
    # data ilustratif Tabel 4.10 (Bab 4): p eksak B-A = 2/2^8, C-A = 2/2^7, C-B = 0,375
    A = [0.5, 0.25, 1, 1 / 3, 0, 0.5, 0.2, 1, 1 / 3, 0.5]
    B = [1, 0.5, 1, 1, 1 / 3, 1, 0.5, 1, 0.5, 1]
    C = [1, 1, 1, 1, 0.5, 0.5, 1, 1, 1, 1]
    assert abs(wilcoxon_eksak(A, B)["p"] - 0.0078125) < 1e-12
    assert abs(wilcoxon_eksak(A, C)["p"] - 0.015625) < 1e-12
    h = wilcoxon_eksak(B, C)
    assert h["W"] == 3.5 and h["m"] == 5 and abs(h["p"] - 0.375) < 1e-12


def test_cocok_scipy_permutasi_lengkap_dengan_ties():
    # dengan ties, SciPy method="exact" memakai distribusi tanpa ties; pembanding yang tepat adalah
    # permutasi tanda lengkap (PermutationMethod dengan n_resamples tak hingga)
    B = np.array([1, 0.5, 1, 1, 1 / 3, 1, 0.5, 1, 0.5, 1])
    C = np.array([1, 1, 1, 1, 0.5, 0.5, 1, 1, 1, 1])
    d = C - B
    d = d[np.abs(d) > 1e-12]
    ref = sps.wilcoxon(d, method=sps.PermutationMethod(n_resamples=np.inf)).pvalue
    assert abs(wilcoxon_eksak(B, C)["p"] - ref) < 1e-12
