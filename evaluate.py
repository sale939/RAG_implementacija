import argparse
import os
import time
from datetime import datetime

import pandas as pd
import ftfy

from ask import NO_ANSWER, answer, get_collection, retrieve
from config import LLM_MODEL, MAX_DISTANCE, QUESTIONS_FILE, TOP_K

UNANSWERABLE = [
    "How do I bake a chocolate cake?",
    "What is the Wi-Fi password in the lab?",
    "Who won the 2022 FIFA World Cup?",
    "What is the price of Bitcoin today?",
    "How do I install Python on Windows?",
    "Who is the CEO of Tesla?",
    "What is the recipe for pizza dough?",
    "When was the first iPhone released?",
    "What does HTTP stand for?",
    "How do I reset my router?",
    "Who wrote the Harry Potter books?",
    "Which team won the NBA championship in 2016?",
    "How do I make cold brew coffee?",
    "What is a vector database?",
    "What is the capital of Australia?",
]
RESULTS_DIR = "rezultati"


def normalize(text):
    return ftfy.fix_text(text).lower().strip().strip(".!?").strip()


parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=TOP_K)
parser.add_argument("--max-distance", type=float, default=MAX_DISTANCE)
parser.add_argument("--limit", type=int, default=0, help="deo A: koliko pitanja (0 = sva)")
parser.add_argument("--skip-retrieval", action="store_true", help="preskoci delove A i B")
parser.add_argument("--generate", type=int, default=0, help="deo C: koliko pitanja proveriti sa modelom")
parser.add_argument("--label", default="eksperiment", help="naziv eksperimenta u tabeli rezultata")
args = parser.parse_args()

os.makedirs(RESULTS_DIR, exist_ok=True)
collection = get_collection()
questions = pd.read_parquet(QUESTIONS_FILE)
questions["answer_norm"] = questions["answer"].apply(normalize)
questions["yes_no"] = questions["answer_norm"].isin(["yes", "no"])

summary = {
    "vreme": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "eksperiment": args.label,
    "model": LLM_MODEL,
    "k": args.k,
    "prag": args.max_distance,
}

if not args.skip_retrieval:
    all_text = " ".join(collection.get(include=["documents"])["documents"]).lower()
    mask = (~questions["yes_no"]) & (questions["answer_norm"].str.len() >= 3)
    mask = mask & questions["answer_norm"].apply(lambda a: a in all_text)
    retr_q = questions[mask]
    if args.limit > 0:
        retr_q = retr_q.sample(min(args.limit, len(retr_q)), random_state=42)

    print(f"=== DEO A: PRETRAGA (k = {args.k}) ===")
    print(f"Pitanja ukupno: {len(questions)}, yes/no: {questions['yes_no'].sum()}, "
          f"koriste se ovde: {len(retr_q)}")

    start = time.time()
    hit_k = 0
    top_1 = 0
    best_distances = []
    n = len(retr_q)
    for i, (question, ans) in enumerate(zip(retr_q["question"], retr_q["answer_norm"]), start=1):
        hits = retrieve(collection, question, args.k)
        texts = [h["text"].lower() for h in hits]
        if any(ans in t for t in texts):
            hit_k += 1
        if ans in texts[0]:
            top_1 += 1
        best_distances.append(hits[0]["distance"])
        if i % 25 == 0:
            print(f"  {i}/{n} pitanja ({time.time() - start:.0f} s)")

    print(f"Hit@{args.k}: {hit_k}/{n} = {hit_k / n:.1%}")
    print(f"Top-1:  {top_1}/{n} = {top_1 / n:.1%}")
    print(f"({time.time() - start:.0f} s)")
    summary.update({"pretraga_pitanja": n, "hit_k": round(hit_k / n, 3), "top_1": round(top_1 / n, 3)})

    unans_distances = [retrieve(collection, q, 1)[0]["distance"] for q in UNANSWERABLE]
    ans_d = pd.Series(best_distances)
    unans_d = pd.Series(unans_distances)

    print("\n=== DEO B: PRAG DISTANCE ===")
    print(f"  pitanja SA odgovorom:  medijana {ans_d.median():.3f}, 90% je ispod {ans_d.quantile(0.9):.3f}")
    print(f"  pitanja BEZ odgovora:  medijana {unans_d.median():.3f}, najmanja {unans_d.min():.3f}")
    print("\n  prag   zadrzano SA odgovorom   odbijeno BEZ odgovora")
    for threshold in [0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]:
        kept = (ans_d <= threshold).mean()
        rejected = (unans_d > threshold).mean()
        print(f"  {threshold:.2f}   {kept:>20.1%}   {rejected:>20.1%}")
    summary["odbijeno_bez_odgovora"] = round((unans_d > args.max_distance).mean(), 3)

if args.generate > 0:
    sample = questions.sample(args.generate, random_state=42)
    print(f"\n=== DEO C: ODGOVORI ({args.generate} pitanja, model {LLM_MODEL}, prag {args.max_distance}) ===")
    rows = []
    start = time.time()
    for question, expected, yes_no in zip(sample["question"], sample["answer_norm"], sample["yes_no"]):
        reply = normalize(answer(collection, question, args.k, args.max_distance)["answer"])
        refused = NO_ANSWER.lower().strip(".") in reply
        if refused:
            ok = False
        elif yes_no:
            ok = reply.startswith(expected)
        else:
            ok = expected in reply
        rows.append({"pitanje": question, "ocekivano": expected, "yes_no": yes_no,
                     "odgovor": reply, "tacno": ok, "odbijeno": refused})
        print(f"  {'OK ' if ok else '-- '} {question[:60]:60}  ocekivano: {expected[:25]:25}  model: {reply[:50]}")

    details = pd.DataFrame(rows)
    details.to_csv(f"{RESULTS_DIR}/odgovori_{args.label}.csv", index=False, encoding="utf-8")
    m = len(details)
    acc = details["tacno"].mean()
    acc_yn = details.loc[details["yes_no"], "tacno"].mean()
    acc_other = details.loc[~details["yes_no"], "tacno"].mean()
    print(f"Tacnih: {details['tacno'].sum()}/{m} = {acc:.1%}  "
          f"(yes/no: {acc_yn:.1%}, ostala: {acc_other:.1%}),  "
          f"odbijenih: {details['odbijeno'].sum()}/{m}  ({time.time() - start:.0f} s)")
    summary.update({"odgovori_pitanja": m, "tacnost": round(acc, 3), "tacnost_yes_no": round(acc_yn, 3),
                    "tacnost_ostala": round(acc_other, 3), "odbijeno": int(details["odbijeno"].sum()),
                    "sekundi_po_pitanju": round((time.time() - start) / m, 1)})

table_file = f"{RESULTS_DIR}/rezultati.csv"
row = pd.DataFrame([summary])
if os.path.exists(table_file):
    row = pd.concat([pd.read_csv(table_file), row], ignore_index=True)
row.to_csv(table_file, index=False, encoding="utf-8")
print(f"\nRezultat upisan u {table_file}")