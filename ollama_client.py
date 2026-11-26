
import requests
from config import EMBED_MODEL, LLM_MODEL, NUM_CTX, OLLAMA_URL


def embed(texts):
    response = requests.post(
        OLLAMA_URL + "/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embeddings"]


def embed_documents(texts):
    texts_with_prefix = ["search_document: " + t for t in texts]
    return embed(texts_with_prefix)


def embed_query(text):
    vectors = embed(["search_query: " + text])
    return vectors[0]


def chat(system_prompt, user_prompt):
    response = requests.post(
        OLLAMA_URL + "/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": NUM_CTX},
        },
        timeout=600,
    )
    response.raise_for_status()
    data = response.json()
    return data["message"]["content"], data.get("prompt_eval_count"), data.get("eval_count")


if __name__ == "__main__":
    print("Duzina vektora pitanja:", len(embed_query("What is a data lake?")))
    print("Broj vektora dokumenata:", len(embed_documents(["first text", "second text"])))
    odgovor, procitano, napisano = chat("You answer in one short sentence.", "What is Python?")
    print("Odgovor:", odgovor)
    print("Tokena:", procitano, napisano)