import argparse
import hashlib
import time

import chromadb
import pandas as pd

from chunking import make_chunks
from config import CHUNK_OVERLAP, CHUNK_WORDS, COLLECTION, DB_DIR, EMBED_MODEL, MIN_WORDS, PASSAGES_FILE
from ollama_client import embed_documents

BATCH_SIZE = 32


parser = argparse.ArgumentParser()
parser.add_argument("--reset", action="store_true", help="obrisi bazu i napravi je ponovo")
parser.add_argument("--chunk-words", type=int, default=CHUNK_WORDS)
parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
args = parser.parse_args()

passages = pd.read_parquet(PASSAGES_FILE)
chunks = make_chunks(passages, max_words=args.chunk_words, overlap=args.overlap)
print("Chunkova za upis:", len(chunks))

with open(PASSAGES_FILE, "rb") as f:
    data_bytes = f.read()
params = f"{EMBED_MODEL}|{args.chunk_words}|{args.overlap}|{MIN_WORDS}"
fingerprint = hashlib.sha256(data_bytes + params.encode()).hexdigest()

client = chromadb.PersistentClient(path=DB_DIR)
try:
    old = client.get_collection(COLLECTION)
except Exception:
    old = None

if (old is not None and not args.reset
        and old.metadata.get("fingerprint") == fingerprint
        and old.count() == len(chunks)):
    print(f"skip: baza je vec aktuelna ({old.count()} chunkova)")
    raise SystemExit

if old is not None:
    client.delete_collection(COLLECTION)
    print("Stara kolekcija obrisana.")

collection = client.create_collection(
    COLLECTION,
    metadata={"hnsw:space": "cosine", "fingerprint": fingerprint},
)

start_time = time.time()
for start in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[start:start + BATCH_SIZE]
    texts = [c["text"] for c in batch]
    vectors = embed_documents(texts)
    collection.upsert(
        ids=[c["id"] for c in batch],
        documents=texts,
        embeddings=vectors,
        metadatas=[{"passage_id": c["passage_id"], "chunk": c["chunk"]} for c in batch],
    )
    done = start + len(batch)
    print(f"  {done}/{len(chunks)} chunkova  ({time.time() - start_time:.0f} s)")

print(f"Gotovo! U bazi: {collection.count()} chunkova, za {time.time() - start_time:.0f} s")