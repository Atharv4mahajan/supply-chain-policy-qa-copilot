from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.embeddings import load_vector_store
from app.pipeline import ask_question

app = FastAPI(title="Supply Chain Policy Q&A Copilot")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "Question cannot be blank.")
    return {"answer": ask_question(load_vector_store(), question)}
