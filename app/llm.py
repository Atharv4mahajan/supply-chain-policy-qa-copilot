from functools import lru_cache

from dotenv import load_dotenv
from langchain_groq import ChatGroq


@lru_cache
def get_llm():
    load_dotenv()
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0)
