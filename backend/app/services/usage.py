"""Usage accounting services kept independent from OpenAI SDK response objects."""
from __future__ import annotations

from app.domain.usage import ApiTokenUsage


class NullUsageRecorder:
    """No-op recorder used by local providers and isolated tests."""

    def record(self, usage: ApiTokenUsage) -> None:
        return None


class RepositoryUsageRecorder:
    """Persistence adapter for usage data; request text is intentionally never stored."""

    def __init__(self, repository):
        self.repository = repository

    def record(self, usage: ApiTokenUsage) -> None:
        self.repository.record_api_token_usage(usage)


class StoredTokenCounter:
    """Counts saved text locally with the configured OpenAI-compatible encoding."""

    def __init__(self, model: str | None):
        import tiktoken

        try:
            self.encoding = tiktoken.encoding_for_model(model or "gpt-4o")
        except KeyError:
            self.encoding = tiktoken.get_encoding("o200k_base")

    @property
    def name(self) -> str:
        return self.encoding.name

    def count(self, texts: list[str]) -> int:
        return sum(len(self.encoding.encode(text, disallowed_special=())) for text in texts if text)


class UsageService:
    """Application service assembling API and local-storage token summaries."""

    def __init__(self, repository, personal_collection_id: str, context_collection_id: str, model: str | None):
        self.repository = repository
        self.personal_collection_id = personal_collection_id
        self.context_collection_id = context_collection_id
        self.counter = StoredTokenCounter(model)

    @staticmethod
    def _empty() -> dict:
        return {
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cached_input_tokens": 0,
            "reasoning_tokens": 0,
        }

    def _api_summary(self) -> dict:
        totals = self.repository.api_token_usage_totals()
        total = self._empty()
        generation = {"total": self._empty(), "chat_response": self._empty(), "tree_processing": self._empty()}
        embeddings = self._empty()
        for item in totals:
            stats = {key: int(item[key] or 0) for key in total}
            for key, value in stats.items():
                total[key] += value
            if item["request_type"] == "embedding":
                for key, value in stats.items():
                    embeddings[key] += value
            elif item["request_type"] == "generation":
                for key, value in stats.items():
                    generation["total"][key] += value
                category = item["category"] if item["category"] in {"chat_response", "tree_processing"} else "tree_processing"
                for key, value in stats.items():
                    generation[category][key] += value
        return {"total": total, "generation": generation, "embeddings": embeddings}

    def summary(self, openai_configured: bool) -> dict:
        texts = self.repository.storage_texts(self.personal_collection_id, self.context_collection_id)
        stored = {
            key: {"tokens": self.counter.count(value), "records": len(value)}
            for key, value in texts.items()
        }
        bounds = self.repository.api_token_usage_bounds()
        return {
            "openai_configured": openai_configured,
            "tracking_started_at": bounds["first_recorded_at"],
            "last_recorded_at": bounds["last_recorded_at"],
            "api": self._api_summary(),
            "stored": {"tokenizer": self.counter.name, **stored},
        }
