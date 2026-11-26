import pandas as pd
import ftfy
from config import CHUNK_OVERLAP, CHUNK_WORDS, MIN_WORDS, PASSAGES_FILE

def clean_text(text):
    text = ftfy.fix_text(text)
    return " ".join(text.split())

def split_words(text, max_words, overlap):
    if overlap >= max_words:
        raise ValueError("overlap mora biti manji od max_words")

    words = text.split()
    if len(words) <= max_words:
        return [text]

    step = max_words - overlap
    pieces = []
    for start in range(0, len(words), step):
        piece = words[start:start + max_words]
        pieces.append(" ".join(piece))
        if start + max_words >= len(words):
            break
    return pieces


def make_chunks(passages, max_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP, min_words=MIN_WORDS):
    df = passages.copy()

    df["text"] = df["passage"].apply(clean_text)
    df["broj_reci"] = df["text"].str.split().str.len()

    pre = len(df)
    df = df[df["broj_reci"] >= min_words]
    posle_kratkih = len(df)
    df = df.drop_duplicates(subset="text")
    print(f"Pasusa: {pre} -> bez kratkih: {posle_kratkih} -> bez duplikata: {len(df)}")

    chunks = []
    for passage_id, text in df["text"].items():
        for i, piece in enumerate(split_words(text, max_words, overlap)):
            chunks.append({
                "id": f"{passage_id}::{i}",
                "text": piece,
                "passage_id": int(passage_id),
                "chunk": i,
            })
    return chunks


if __name__ == "__main__":
    passages = pd.read_parquet(PASSAGES_FILE)
    chunks = make_chunks(passages)

    print("Ukupno chunkova:", len(chunks))
    duzine = pd.Series([len(c["text"].split()) for c in chunks])
    print("Duzina chunkova (reci):")
    print(duzine.describe())

    iseceni = [c for c in chunks if c["chunk"] == 1]
    primer_id = iseceni[0]["passage_id"]
    for c in chunks:
        if c["passage_id"] == primer_id:
            print("\n---", c["id"], "---")
            print(c["text"][:300], "...")