from functools import lru_cache

from dotenv import load_dotenv
from langchain_groq import ChatGroq


@lru_cache
def get_llm():
    load_dotenv()
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0)


def get_judge_model_name():
    import os
    load_dotenv()
    return os.getenv("RAGAS_JUDGE_MODEL", "qwen/qwen3.8-27b")


@lru_cache
def get_judge_llm():
    return ChatGroq(model=get_judge_model_name(), temperature=0)
