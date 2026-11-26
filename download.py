import pandas as pd

BASE = "hf://datasets/rag-datasets/rag-mini-wikipedia/"

passages = pd.read_parquet(BASE + "data/passages.parquet/part.0.parquet")
questions = pd.read_parquet(BASE + "data/test.parquet/part.0.parquet")



print(questions.shape)
print(questions.columns)
print(questions.head(3))


print(passages.shape)
print(passages.columns)
print(passages.head(3))


passages.to_parquet("data/passages.parquet")
questions.to_parquet("data/questions.parquet")

