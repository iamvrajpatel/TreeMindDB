"""Generation adapters deliberately isolate provider-specific API behavior."""
from __future__ import annotations
import os
import httpx

class UnavailableGenerationProvider:
    provider_name = "unavailable"
    model_id = None

    def generate(self, prompt: str) -> str:
        raise RuntimeError("No generation provider is configured")

class OllamaGenerationProvider:
    provider_name = "ollama"

    def __init__(self, model: str, base_url: str | None = None):
        self.model_id = model
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")

    def generate(self, prompt: str) -> str:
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

    def __init__(self, client, model: str):
        self.client = client
        self.model_id = model

    def generate(self, prompt: str) -> str:
        response = self.client.responses.create(model=self.model_id, input=prompt)
        output = getattr(response, "output_text", None)
        if not isinstance(output, str) or not output.strip():
            raise RuntimeError("OpenAI Responses API returned no text output")
        return output
