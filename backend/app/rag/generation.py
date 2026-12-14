"""Generation adapters deliberately isolate provider-specific API behavior."""
from __future__ import annotations
import os
import httpx
from app.domain.usage import ApiTokenUsage
from app.services.usage import NullUsageRecorder

class UnavailableGenerationProvider:
    provider_name = "unavailable"
    model_id = None

    def generate(self, prompt: str, *, usage_category: str = "tree_processing", usage_operation: str = "generation") -> str:
        raise RuntimeError("No generation provider is configured")

class OllamaGenerationProvider:
    provider_name = "ollama"

    def __init__(self, model: str, base_url: str | None = None):
        self.model_id = model
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")

    def generate(self, prompt: str, *, usage_category: str = "tree_processing", usage_operation: str = "generation") -> str:
        response = httpx.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model_id, "prompt": prompt, "stream": False},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["response"]


class OpenAIResponsesGenerationProvider:
    """Adapter for the official OpenAI Responses API."""

    provider_name = "openai"

    def __init__(self, client, model: str, usage_recorder=None):
        self.client = client
        self.model_id = model
        self.usage_recorder = usage_recorder or NullUsageRecorder()

    def generate(self, prompt: str, *, usage_category: str = "tree_processing", usage_operation: str = "generation") -> str:
        response = self.client.responses.create(model=self.model_id, input=prompt)
        usage = getattr(response, "usage", None)
        if usage is not None:
            input_details = getattr(usage, "input_tokens_details", None)
            output_details = getattr(usage, "output_tokens_details", None)
            self.usage_recorder.record(ApiTokenUsage(
                provider=self.provider_name,
                request_type="generation",
                category=usage_category,
                operation=usage_operation,
                model=self.model_id,
                input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
                total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
                cached_input_tokens=int(getattr(input_details, "cached_tokens", 0) or 0),
                reasoning_tokens=int(getattr(output_details, "reasoning_tokens", 0) or 0),
            ))
        output = getattr(response, "output_text", None)
        if not isinstance(output, str) or not output.strip():
            raise RuntimeError("OpenAI Responses API returned no text output")
        return output
