import math

import numpy as np


def _rankdata(values):
    """Peringkat naik dengan peringkat rata-rata untuk nilai yang sama."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def friedman(*groups):
    """Uji Friedman (Persamaan 2.10) dengan koreksi ties (Persamaan 4.3).

    Peringkat 1 = skor terbaik (tertinggi). Untuk derajat bebas 2, p = exp(-chi2/2).
    """
    X = np.column_stack(groups).astype(float)
    n, k = X.shape
    R = np.array([_rankdata(-row) for row in X])
    Rj = R.sum(axis=0)
    chi2 = 12 / (n * k * (k + 1)) * (Rj ** 2).sum() - 3 * n * (k + 1)
    ties = 0
    for row in X:
        _, counts = np.unique(row, return_counts=True)
        ties += sum(t ** 3 - t for t in counts)
    corr = 1 - ties / (n * (k ** 3 - k))
    chi2_c = chi2 / corr if corr > 0 else float("nan")
    df = k - 1
    if df == 2:
        p = math.exp(-chi2_c / 2)
    else:
        from scipy.stats import chi2 as _chi2
        p = float(_chi2.sf(chi2_c, df))
    return {"chi2": chi2, "chi2_ties": chi2_c, "rank_sums": Rj.tolist(), "p": p}


def wilcoxon(x, y):
    """Wilcoxon signed-rank (Persamaan 2.11 dan 4.4), selisih d = y - x.

    Selisih nol dikeluarkan; p-value dua sisi dari pendekatan normal dengan
    koreksi kontinuitas dan koreksi ties.
    """
    d = np.asarray(y, dtype=float) - np.asarray(x, dtype=float)
    d = d[d != 0]
    m = len(d)
    if m == 0:
        return {"W+": 0.0, "W-": 0.0, "W": 0.0, "m": 0, "z": 0.0, "p": 1.0}
    r = _rankdata(np.abs(d))
    w_pos, w_neg = r[d > 0].sum(), r[d < 0].sum()
    W = min(w_pos, w_neg)
    mu = m * (m + 1) / 4
    _, counts = np.unique(np.abs(d), return_counts=True)
    var = m * (m + 1) * (2 * m + 1) / 24 - sum(t ** 3 - t for t in counts) / 48
    diff = W - mu
    cc = 0.5 * np.sign(diff) if diff != 0 else 0.0
    z = (diff - cc) / math.sqrt(var)
    p = min(1.0, 2 * _norm_sf(abs(z)))
    return {"W+": float(w_pos), "W-": float(w_neg), "W": float(W), "m": m, "z": float(z), "p": p}


def holm(pvalues, alpha=0.05):
    """Koreksi Holm-Bonferroni (Persamaan 2.12). pvalues: dict nama -> p."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    result, still_rejecting = {}, True
    for i, (name, p) in enumerate(items, start=1):
        limit = alpha / (m - i + 1)
        reject = still_rejecting and p <= limit
        if not reject:
            still_rejecting = False
        result[name] = {"p": p, "limit": limit, "reject_H0": reject}
    return result


def cohen_kappa(a, b):
    """Cohen's kappa (Persamaan 4.5) untuk dua annotator; a, b = label relevansi 0/1 per pasangan query-chunk."""
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in np.union1d(a, b))
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"po": po, "pe": pe, "kappa": kappa}
