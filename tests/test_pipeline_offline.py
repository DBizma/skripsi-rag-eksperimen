"""Uji jalur dense dan hybrid tanpa internet: BERT kecil berbobot acak dan vocab dari korpus.
Hanya memeriksa alur (bentuk vektor, normalisasi, urutan RRF), bukan kualitas retrieval."""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from ragexp.corpus import load_chunks
from ragexp.embed import TransformerEmbedder
from ragexp.pipeline import Retriever
from ragexp.rrf import rrf
from ragexp.tokenize import tokenize

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "korpus_128.jsonl")
QUERY = ("Bagaimana prosedur pengesahan buku tabungan apabila penerima manfaat lansia "
         "PKH Plus tidak mampu membubuhkan tanda tangan?")


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    chunks = load_chunks(DATA)
    words = sorted({t for c in chunks for t in tokenize(c["teks"])})
    vocab = tmp_path_factory.mktemp("tok") / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words), encoding="utf-8")
    tok = transformers.BertTokenizerFast(vocab_file=str(vocab))
    torch.manual_seed(0)
    cfg = transformers.BertConfig(vocab_size=len(words) + 5, hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64, max_position_embeddings=512)
    emb = TransformerEmbedder(model=transformers.BertModel(cfg), tokenizer=tok, max_length=512)
    return Retriever(chunks, embedder=emb)


def test_matriks_dense(retriever):
    assert retriever.matrix.shape == (271, 32)
    assert np.allclose(np.linalg.norm(retriever.matrix, axis=1), 1)


def test_tiga_skenario(retriever):
    s, d, h = retriever.sparse(QUERY), retriever.dense(QUERY), retriever.hybrid(QUERY)
    assert len(s) == len(d) == len(h) == 10
    assert "PKH_p11_c2_s2" in s[:5]  # potongan "cap jari" muncul di BM25 top-5
    assert h == rrf([s, d], k=60, top_k=10)[0]
    assert set(h) <= set(s) | set(d)
