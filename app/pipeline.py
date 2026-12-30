import argparse

from app.embeddings import load_vector_store
from app.rag import generate_answer
from app.retriever import retrieve_documents


def ask_question(vector_store, question: str):
    docs = retrieve_documents(vector_store, question)
    return generate_answer(question, docs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="Who approves purchases above USD 50,000?")
    args = parser.parse_args()
    print(ask_question(load_vector_store(), args.question))
