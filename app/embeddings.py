from functools import lru_cache
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "chroma_db"


@lru_cache
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=MODEL)


def build_vector_store(chunks: list[str], source: str = "policy.pdf"):
    import hashlib

    if not chunks:
        raise ValueError("No text chunks to store.")
    store = load_vector_store()
    ids = [hashlib.sha256(f"{source}:{i}:{text}".encode()).hexdigest()
           for i, text in enumerate(chunks)]
    # Replace previously indexed chunks for this source when re-ingesting.
    old = store.get(where={"source": source})["ids"]
    store.add_texts(chunks, ids=ids, metadatas=[{"source": source, "chunk": i + 1} for i in range(len(chunks))])
    stale = list(set(old) - set(ids))
    if stale:
        store.delete(ids=stale)
    return store


@lru_cache
def load_vector_store():
    return Chroma(persist_directory=str(DB_PATH), embedding_function=get_embeddings())
