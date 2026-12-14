"""Process configuration loaded consistently from the project root."""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env", override=False)

def _truthy(value: str | None) -> bool: return (value or "").strip().lower() in {"1","true","yes","on"}

@dataclass(frozen=True)
class Settings:
    data_dir: Path
    cors_origins: list[str]
    ollama_base_url: str
    ollama_model: str | None
    ollama_embedding_model: str | None
    openai_api_key: str | None
    openai_model: str | None
    laya_device: str | None
    laya_preload: bool
    context_window_tokens: int
    context_retain_tokens: int

    @classmethod
    def load(cls) -> "Settings":
        configured = Path(os.getenv("TREEMIND_DATA_DIR", "data"))
        data_dir = configured if configured.is_absolute() else PROJECT_ROOT / configured
        openai_api_key = os.getenv("OPENAI_API_KEY") or None
        openai_model = os.getenv("OPENAI_MODEL") or None
        if bool(openai_api_key) != bool(openai_model):
            raise ValueError("OPENAI_API_KEY and OPENAI_MODEL must be configured together")
        return cls(
            data_dir=data_dir,
            cors_origins=[value.strip() for value in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if value.strip()],
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL") or None,
            ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL") or None,
            openai_api_key=openai_api_key,
            openai_model=openai_model,
            laya_device=os.getenv("LAYA_DEVICE") or None,
            laya_preload=_truthy(os.getenv("LAYA_PRELOAD")),
            context_window_tokens=int(os.getenv("CONTEXT_WINDOW_TOKENS", "100000")),
            context_retain_tokens=int(os.getenv("CONTEXT_RETAIN_TOKENS", "10000")),
        )
