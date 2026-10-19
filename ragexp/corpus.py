import json

# Korpus chunk yang telah disiapkan sebelumnya, dipakai apa adanya
# (data/juknis_extracted_normalized.jsonl, SHA-256 ff1b970b...7583).
PREFIX = {"PKH Plus": "PKH", "ASPD": "ASPD"}


def chunk_id(meta):
    """Format chunk_id: <program>_p<halaman PDF>_c<urutan chunk>, contoh PKH_p11_c2.

    Halaman adalah nomor halaman berkas PDF (bukan nomor yang tercetak di dokumen).
    """
    return f"{PREFIX[meta['nama_bansos']]}_p{meta['page_number']:02d}_c{meta['chunk_index']}"


def load_chunks(path):
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            meta = row["metadata"]
            chunks.append({
                "chunk_id": chunk_id(meta),
                "dokumen": meta["sumber"],
                "halaman": meta["page_number"],
                "judul_halaman": meta.get("judul_halaman", ""),
                "teks": row["text"],
            })
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_id tidak unik"
    return chunks
