from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.core.container import Container
from app.core.settings import Settings
from app.domain.models import SearchMode
from app.rag.generation import OpenAIResponsesGenerationProvider
from app.api.routes import models, usage as usage_route


class FakeResponses:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            output_text="OpenAI reply",
            usage=SimpleNamespace(
                input_tokens=11,
                output_tokens=7,
                total_tokens=18,
                input_tokens_details=SimpleNamespace(cached_tokens=2),
                output_tokens_details=SimpleNamespace(reasoning_tokens=3),
            ),
        )


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        data = []
        for index, text in enumerate(kwargs["input"]):
            vector = np.zeros(1536, dtype=np.float32)
            vector[sum(text.encode()) % 1536] = index + 1
            data.append(SimpleNamespace(index=index, embedding=vector.tolist()))
        return SimpleNamespace(data=list(reversed(data)), usage=SimpleNamespace(prompt_tokens=5, total_tokens=5))


class FakeOpenAI:
    def __init__(self, api_key):
        self.api_key = api_key
        self.responses = FakeResponses()
        self.embeddings = FakeEmbeddings()


class NoLaya:
    available = False
    state = "disabled"
    reason = "disabled for test"

    def __init__(self, settings):
        self.settings = settings


def openai_settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        cors_origins=["http://localhost:3000"],
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.2:3b",
        ollama_embedding_model="nomic-embed-text",
        openai_api_key="test-key",
        openai_model="gpt-test",
        laya_device=None,
        laya_preload=False,
        context_window_tokens=100_000,
        context_retain_tokens=10_000,
    )


def local_settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        cors_origins=["http://localhost:3000"],
        ollama_base_url="http://localhost:11434",
        ollama_model=None,
        ollama_embedding_model=None,
        openai_api_key=None,
        openai_model=None,
        laya_device=None,
        laya_preload=False,
        context_window_tokens=100_000,
        context_retain_tokens=10_000,
    )


def fake_openai_factory(created):
    def factory(api_key):
        client = FakeOpenAI(api_key)
        created.append(client)
        return client

    return factory


def disable_laya(monkeypatch):
    monkeypatch.setattr("app.core.container.LayaDecisionRouter", NoLaya)


def test_responses_adapter_uses_model_and_output_text():
    client = FakeOpenAI("test-key")
    provider = OpenAIResponsesGenerationProvider(client, "gpt-test")

    assert provider.generate("hello") == "OpenAI reply"
    assert client.responses.calls == [{"model": "gpt-test", "input": "hello"}]


def test_openai_is_preferred_and_uses_official_embedding_api(tmp_path, monkeypatch):
    disable_laya(monkeypatch)
    clients = []
    container = Container(str(tmp_path), openai_settings(tmp_path), fake_openai_factory(clients))

    assert container.generation.provider_name == "openai"
    assert container.generation.model_id == "gpt-test"
    assert container.embeddings.model_id == "text-embedding-3-small"
    status = models(container)
    assert status["generation"] == {"configured": True, "provider": "openai", "model": "gpt-test"}
    assert "base_url" not in status["generation"]
    vectors = container.embeddings.embed(["first", "second"])
    assert vectors.shape == (2, 1536)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert clients[0].embeddings.calls[-1] == {
        "model": "text-embedding-3-small",
        "input": ["first", "second"],
        "encoding_format": "float",
    }


def test_usage_summary_records_generation_and_embedding_tokens(tmp_path, monkeypatch):
    disable_laya(monkeypatch)
    clients = []
    container = Container(str(tmp_path), openai_settings(tmp_path), fake_openai_factory(clients))

    container.generation.generate("answer", usage_category="chat_response", usage_operation="personal_assistant_answer")
    container.generation.generate("store", usage_category="tree_processing", usage_operation="fact_extraction")
    container.embeddings.embed(["fact text"])

    summary = usage_route(container)
    assert summary["api"]["generation"]["chat_response"]["total_tokens"] == 18
    assert summary["api"]["generation"]["tree_processing"]["total_tokens"] == 18
    assert summary["api"]["embeddings"]["input_tokens"] == 5
    assert summary["api"]["total"]["total_tokens"] == 41
    assert summary["api"]["generation"]["chat_response"]["cached_input_tokens"] == 2
    assert summary["api"]["generation"]["chat_response"]["reasoning_tokens"] == 3


def test_usage_summary_separates_current_storage_categories(tmp_path, monkeypatch):
    disable_laya(monkeypatch)
    container = Container(str(tmp_path), local_settings(tmp_path))
    container.personal_knowledge.persist_source("The source document is retained.", "resume.md")
    container.personal_knowledge.persist_items([{
        "path": ["Projects"],
        "kind": "project",
        "topic": "TreeMind",
        "content": "TreeMind stores personal knowledge.",
        "fact_key": "project:treemind",
    }])
    conversation = container.active_context.get_or_create(None)
    archived = container.active_context.append(conversation.id, "user", "This turn will be archived.")[0]
    container.active_context.append(conversation.id, "assistant", "This turn remains active.")
    container.repository.archive_context_segments([archived])

    summary = usage_route(container)
    assert summary["openai_configured"] is False
    assert summary["stored"]["durable_facts"]["tokens"] > 0
    assert summary["stored"]["sources"]["tokens"] > 0
    assert summary["stored"]["active_context"]["tokens"] > 0
    assert summary["stored"]["archived_context"]["tokens"] > 0


def test_openai_startup_reembeds_existing_vectors(tmp_path, monkeypatch):
    disable_laya(monkeypatch)
    old = Container(str(tmp_path), local_settings(tmp_path))
    collection = old.repository.create_collection("archive", max_leaf_size=2, minimum_split_size=2)
    old.ingestion.ingest_bytes(collection.id, "notes.txt", b"OpenAI migration preserves searchable notes.")

    clients = []
    migrated = Container(str(tmp_path), openai_settings(tmp_path), fake_openai_factory(clients))
    config = migrated.repository.get_collection(collection.id)
    result = migrated.retrieval.search(collection.id, "searchable notes", SearchMode.EXACT)

    assert collection.id in migrated.migrated_collections
    assert config.embedding_model == "text-embedding-3-small"
    assert config.embedding_dimension == 1536
    assert result.hits and result.hits[0].text == "OpenAI migration preserves searchable notes."


def test_partial_openai_configuration_is_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    with pytest.raises(ValueError, match="must be configured together"):
        Settings.load()
