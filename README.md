# RAG sistem nad Wikipedia pasusima

Implementacija RAG (Retrieval-Augmented Generation) sistema od nule, na lokalnim modelima (Ollama) i vektorskoj bazi ChromaDB. Sistem odgovara na pitanja **isključivo na osnovu dokumenata**, navodi izvore i odbija da odgovori kada odgovor nije u dokumentima.


## Podaci

Dataset: [`rag-datasets/rag-mini-wikipedia`](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia) (Hugging Face)

- **3.200 pasusa** iz Wikipedia članaka (korpus)
- **918 pitanja sa tačnim odgovorima** (od toga 410 yes/no), koriste se za evaluaciju

Dataset je izabran zato što ima gotova pitanja sa odgovorima, što omogućava merenje kvaliteta sistema.

## Arhitektura

| Komponenta | Izbor |
|---|---|
| Embedding model | `nomic-embed-text` (768 dimenzija, prefiksi `search_document:` / `search_query:`) |
| Jezički model | `llama3.2:1b`, temperatura 0 (determinističko ponašanje), `num_ctx` 4096 |
| Vektorska baza | ChromaDB (persistent), kosinusna distanca |
| Chunking | 150 reči, preklapanje 30 reči |
| Pretraga | k = 3, prag distance 0,35 |

## Struktura projekta

| Fajl | Uloga |
|---|---|
| `config.py` | sva podešavanja na jednom mestu |
| `download.py` | preuzimanje dataseta sa Hugging Face-a u `data/` |
| `explore.ipynb` | istraživačka analiza podataka (EDA) |
| `ollama_client.py` | komunikacija sa Ollamom: embeddings i chat |
| `chunking.py` | čišćenje teksta i deljenje na chunkove |
| `ingest.py` | punjenje vektorske baze |
| `ask.py` | postavljanje pitanja |
| `evaluate.py` | merenje kvaliteta: pretraga, prag, odgovori |
| `rezultati/` | tabela svih eksperimenata i odgovori po pitanjima |

## Pokretanje

Potrebno: Python 3.13+ i [Ollama](https://ollama.com).

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull llama3.2:1b

python ingest.py                               # punjenje baze, ~12-14 min
python ask.py "Who founded Montevideo?"        # jedno pitanje
python ask.py                                  # interaktivni rezim
python ask.py "Who founded Montevideo?" --debug   # prikaz distanci, chunkova i tokena
python evaluate.py --generate 50 --label test  # evaluacija
```

Podaci su već u folderu `data/`, pa `download.py` nije neophodan. `ingest.py` preskače ponovno punjenje ako se podaci i parametri nisu promenili (sha256 otisak). Opcija `--reset` puni bazu ispočetka.

## Odluke zasnovane na analizi podataka (EDA)

| Nalaz | Odluka |
|---|---|
| Pasusi su veoma različite dužine, 231 pasus ima više od 150 reči | duže pasuse deliti na chunkove od 150 reči, sa preklapanjem od 30 reči da se ne izgubi kontekst na granici |
| 185 pasusa ima manje od 5 reči (prazni ili samo naslovi) | izbaciti ih (3.200 → 3.015) |
| Postoje duplikati | izbaciti ih (3.015 → 3.014) |
| 482 pasusa (15%) imaju oštećena slova (`JosÃ©` umesto `José`) | popraviti bibliotekom `ftfy` |
| Pitanja i pasusi nisu povezani id-jem | Hit@k meriti proverom da li se tekst odgovora nalazi u pronađenim chunkovima |

Rezultat: **3.260 chunkova**, medijana 55 reči, maksimum 150. Punjenje baze traje oko 12-14 minuta.

## Evaluacija

### Pretraga (bez jezičkog modela, 364 pitanja čiji se odgovor nalazi u korpusu)

| Metrika | Rezultat |
|---|---|
| **Hit@3**: tačan odgovor je u nekom od 3 pronađena chunka | **80,2%** |
| **Top-1**: tačan odgovor je u prvom chunku | **68,1%** |

### Kalibracija praga distance

Prag 0,6 nije odbijao nijedno pitanje: na ovom datasetu sve distance su ispod 0,6. Zato je prag izmeren na pitanjima sa odgovorom i na 15 pitanja čiji odgovor nije u korpusu:

- pitanja SA odgovorom: medijana distance 0,203, 90% je ispod 0,321
- pitanja BEZ odgovora: medijana 0,410, najmanja 0,272

| Prag | Zadržano pitanja sa odgovorom | Odbijeno pitanja bez odgovora |
|---|---|---|
| 0,30 | 86,5% | 86,7% |
| **0,35** | **95,3%** | **73,3%** |
| 0,40 | 98,9% | 53,3% |
| 0,60 | 100,0% | 0,0% |

### Odgovori (50 nasumičnih pitanja, `random_state=42`)

| Eksperiment | Tačnost | yes/no | ostala | Odbijeno |
|---|---|---|---|---|
| 1. početno | 50,0% | 62,5% | 38,5% | 8 / 50 |
| 2. posle popravke slova (`ftfy`) | 50,0% | 58,3% | 42,3% | 8 / 50 |


### Efekat popravke oštećenih slova (ftfy)

| | Pre | Posle |
|---|---|---|
| Pitanja merljiva u pretrazi | 361 | 364 |
| Hit@3 | 79,8% | 80,2% |
| Top-1 | 68,4% | 68,1% |
| Tačnost odgovora | 50,0% | 50,0% |

## Analiza grešaka

Pretraga donese tačan podatak u oko 80% slučajeva, a tačan konačan odgovor dobija se u 50%. **Usko grlo je jezički model.**

| Tip greške | Primer |
|---|---|
| yes/no kontradikcija (model tvrdi suprotno od konteksta) | *Is a leopard larger than a cheetah?* → "No, a leopard is smaller..." (tačno: yes) |
| nepotpun odgovor | *Who got Seward elected to the senate?* → "Seward was elected to the senate" (bez imena Weed) |
| pitanje bez subjekta ili sa zamenicom | *When did **he** become a professor?* |
| slovna greška u pitanju | *What do **turles** use to breathe?* → prag odbija pitanje |
| stroga metrika | *What is the biggest city in Finland?* → "Helsinki" (očekivano: "Greater Helsinki") |
| oštećena slova u podacima | *Comăneci* → popravljeno pomoću ftfy |


## Napomena o izradi

Pri izradi projekta korišćen je AI asistent kao mentor (objašnjenja, pregled koda i pomoć pri analizi).