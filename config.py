"""Central configuration, logging, and shared LLM/tracing setup for StudyMate."""

import logging
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "studymate_docs"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
)
RERANK_MODEL = os.getenv(
    "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "false").lower() == "true"

LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "StudyMate")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", os.getenv("LANGCHAIN_ENDPOINT", ""))
LANGSMITH_AGENT_ID = os.getenv("LANGSMITH_AGENT_ID", "")
LANGSMITH_AGENT_ENVIRONMENT = os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "")


def get_logger(name: str = "studymate") -> logging.Logger:
    """Return a configured logger for backend diagnostics without exposing secrets."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def configure_langsmith() -> bool:
    """Enable LangSmith tracing environment variables when an API key is set."""
    if (
        LANGCHAIN_TRACING_V2.lower() == "true"
        and LANGCHAIN_API_KEY
        and not LANGCHAIN_API_KEY.startswith("your_")
    ):
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = LANGCHAIN_API_KEY
        os.environ["LANGSMITH_API_KEY"] = LANGCHAIN_API_KEY
        if LANGSMITH_ENDPOINT:
            os.environ["LANGSMITH_ENDPOINT"] = LANGSMITH_ENDPOINT
            os.environ["LANGCHAIN_ENDPOINT"] = LANGSMITH_ENDPOINT
        if LANGSMITH_AGENT_ID:
            os.environ["LANGSMITH_AGENT_ID"] = LANGSMITH_AGENT_ID
            os.environ.pop("LANGCHAIN_PROJECT", None)
            os.environ.pop("LANGSMITH_PROJECT", None)
            if LANGSMITH_AGENT_ENVIRONMENT:
                os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = LANGSMITH_AGENT_ENVIRONMENT
        else:
            os.environ["LANGCHAIN_PROJECT"] = LANGCHAIN_PROJECT
            os.environ["LANGSMITH_PROJECT"] = LANGCHAIN_PROJECT
        return True
    return False


def get_llm(
    temperature: float = 0.2,
    model_name: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Return a configured Gemini chat model, or raise ValueError if key is missing."""
    api_key = os.getenv("GOOGLE_API_KEY", GOOGLE_API_KEY)
    if not api_key or api_key.startswith("your_"):
        raise ValueError(
            "GOOGLE_API_KEY is not configured. Please add your Gemini API key to the .env file."
        )
    selected_model = model_name or os.getenv("GEMINI_MODEL", GEMINI_MODEL)
    return ChatGoogleGenerativeAI(
        model=selected_model,
        google_api_key=api_key,
        temperature=temperature,
    )
