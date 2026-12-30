from pathlib import Path

from app.chunker import chunk_text
from app.embeddings import build_vector_store
from app.pdf_reader import extract_text

POLICY = Path(__file__).resolve().parent.parent / "data" / "policy.pdf"


def main():
    chunks = chunk_text(extract_text(str(POLICY)))
    build_vector_store(chunks, source=POLICY.name)
    print(f"Indexed {len(chunks)} chunks from {POLICY.name}.")


if __name__ == "__main__":
    main()
