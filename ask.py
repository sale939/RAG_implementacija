import argparse

import chromadb

from config import COLLECTION, DB_DIR, MAX_DISTANCE, TOP_K
from ollama_client import chat, embed_query

NO_ANSWER = "I could not find this in the provided documents."

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions using ONLY the CONTEXT below. "
    "If the context does not contain the answer, reply exactly: \"" + NO_ANSWER + "\" "
    "Do not use your own knowledge. "
    "Answer the question directly in one or two short sentences."
)


def get_collection():
    return chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)


def retrieve(collection, question, k=TOP_K):
    result = collection.query(query_embeddings=[embed_query(question)], n_results=k)
    hits = []
    for i in range(len(result["ids"][0])):
        hits.append({
            "id": result["ids"][0][i],
            "text": result["documents"][0][i],
            "passage_id": result["metadatas"][0][i]["passage_id"],
            "distance": result["distances"][0][i],
        })
    return hits


def build_prompt(question, hits):
    parts = ["CONTEXT:"]
    for h in hits:
        parts.append("[passage " + str(h["passage_id"]) + "]\n" + h["text"])
    context = "\n\n".join(parts)
    return context + "\n\nQUESTION: " + question


def answer(collection, question, k=TOP_K, max_distance=MAX_DISTANCE):
    hits = retrieve(collection, question, k)
    used = [h for h in hits if h["distance"] <= max_distance]

    if len(used) == 0:
        return {"answer": NO_ANSWER, "retrieved": hits, "used": [], "prompt_tokens": None}

    reply, prompt_tokens, answer_tokens = chat(SYSTEM_PROMPT, build_prompt(question, used))
    return {"answer": reply.strip(), "retrieved": hits, "used": used, "prompt_tokens": prompt_tokens}


def show(question, result, debug=False):
    print("\nQ: " + question)
    print("A: " + result["answer"])

    used_ids = [h["id"] for h in result["used"]]
    if used_ids and NO_ANSWER not in result["answer"]:
        print("Izvori:", ", ".join("passage " + str(h["passage_id"]) for h in result["used"]))

    if debug:
        print("Pronadjeni chunkovi (distanca, id):")
        for h in result["retrieved"]:
            mark = "used" if h["id"] in used_ids else "below threshold"
            print(f"  {h['distance']:.3f}  {h['id']}  ({mark})")
            print("      " + h["text"][:200] + " ...")
        if result["prompt_tokens"] is not None:
            print("Tokena u promptu:", result["prompt_tokens"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", help="pitanje; ako se izostavi, program pita u petlji")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--max-distance", type=float, default=MAX_DISTANCE)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    collection = get_collection()
    if args.question:
        show(args.question, answer(collection, args.question, args.k, args.max_distance), args.debug)
    else:
        while True:
            question = input("\nQuestion (Enter za kraj): ").strip()
            if question == "":
                break
            show(question, answer(collection, question, args.k, args.max_distance), args.debug)