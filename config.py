OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:1b"
NUM_CTX = 4096

PASSAGES_FILE = "data/passages.parquet"
QUESTIONS_FILE = "data/questions.parquet"

DB_DIR = "chroma_db"
COLLECTION = "wiki"

CHUNK_WORDS = 150
CHUNK_OVERLAP = 30
MIN_WORDS = 5

TOP_K = 3
MAX_DISTANCE = 0.35
