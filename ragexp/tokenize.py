import re


def tokenize(text):
    """Tokenisasi BM25 (Subbab 4.3.3): huruf kecil, hapus tanda baca, pisah spasi.

    Tanpa stemming dan tanpa penghapusan stopword. Titik pemisah ribuan
    (2.000.000) digabung dulu supaya angka tidak terpecah.
    """
    text = text.lower()
    text = re.sub(r"(?<=\d)\.(?=\d)", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.split()
