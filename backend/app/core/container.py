from __future__ import annotations
from pathlib import Path
from app.storage.repository import SqliteTreeRepository
from app.storage.vector_store import BinaryVectorStore
from app.embeddings.providers import DeterministicEmbeddingProvider, OllamaEmbeddingProvider, OpenAIEmbeddingProvider
from app.ingestion.extractors import SafeTextExtractor
from app.services.tree_builder import HierarchicalKMeansBuilder
from app.services.ingestion import IngestionService
from app.services.embedding_migration import EmbeddingMigrationService
from app.services.retrieval import RetrievalService
from app.routing.routers import CentroidRouter,LayaDecisionRouter
from app.core.settings import Settings
from app.rag.generation import UnavailableGenerationProvider, OllamaGenerationProvider, OpenAIResponsesGenerationProvider
from app.services.chat import ChatService
from app.services.chat_memory import ChatMemoryService
from app.services.memory import MemoryAgent, ClusterLabeler
from app.services.personal_knowledge import PersonalKnowledgeService
from app.services.personal_assistant import PersonalAssistantService
from app.services.personal_answer import PersonalAssistantAnswerer
from app.services.context_memory import ActiveContextService
from app.services.context_assistant import ContextFirstAssistant
from app.services.chat_tools import LayaChatToolRouter, StoreCurrentContextTool
from app.services.conversation_history import ConversationHistoryService
from app.services.usage import RepositoryUsageRecorder, UsageService
from dataclasses import replace

class Container:
    def __init__(self, data_dir:str | None = None, settings: Settings | None = None, openai_client_factory=None):
        self.settings=settings or Settings.load(); path=Path(data_dir) if data_dir else self.settings.data_dir; path.mkdir(parents=True,exist_ok=True)
        self.repository=SqliteTreeRepository(str(path/"treemind.db"))
        self.usage_recorder=RepositoryUsageRecorder(self.repository)
        self.openai_client = None
        self.embedding_status={"mode":"demo","reason":"No semantic embedding provider configured"}
        # Explicit data directories are used by the deterministic demo/test
        # adapter. The normal application runtime (no override) uses Ollama.
        if self.settings.openai_api_key:
            self.openai_client = self._create_openai_client(openai_client_factory)
            self.embeddings = OpenAIEmbeddingProvider(self.openai_client, usage_recorder=self.usage_recorder)
            self.generation = OpenAIResponsesGenerationProvider(self.openai_client, self.settings.openai_model, self.usage_recorder)
            self.embedding_status = {"mode":"semantic","reason":None}
        elif self.settings.ollama_embedding_model and data_dir is None:
            try:
                self.embeddings=OllamaEmbeddingProvider(self.settings.ollama_embedding_model,self.settings.ollama_base_url)
                self.embedding_status={"mode":"semantic","reason":None}
            except Exception as exc:
                self.embeddings=DeterministicEmbeddingProvider()
                self.embedding_status={"mode":"degraded","reason":f"Ollama embeddings unavailable: {exc.__class__.__name__}"}
        else:
            self.embeddings=DeterministicEmbeddingProvider()
        self.vectors=BinaryVectorStore(str(path/"vectors")); self.laya=LayaDecisionRouter(self.settings)
        self.embedding_migration = EmbeddingMigrationService(
            self.repository,
            self.vectors,
            self.embeddings,
            HierarchicalKMeansBuilder(),
        )
        self.migrated_collections = (
            self.embedding_migration.migrate_incompatible_collections()
            if self.settings.openai_api_key
            else []
        )
        self.ingestion=IngestionService(self.repository,self.vectors,self.embeddings,SafeTextExtractor(),HierarchicalKMeansBuilder())
        self.retrieval=RetrievalService(self.repository,self.vectors,self.embeddings,CentroidRouter(),self.laya)
        if not self.settings.openai_api_key and self.settings.ollama_model:
            self.generation=OllamaGenerationProvider(self.settings.ollama_model,self.settings.ollama_base_url)
        elif not self.settings.openai_api_key:
            self.generation=UnavailableGenerationProvider()
        self.chat=ChatService(self.retrieval,self.generation)
        self.chat_memory_collection=self._embedding_collection("chat-memory",branching_factor=3,max_leaf_size=4,minimum_split_size=2)
        # Chat memory should form inspectable branches after a handful of durable notes, not 128.
        if self.chat_memory_collection.max_leaf_size != 4 or self.chat_memory_collection.branching_factor != 3 or self.chat_memory_collection.minimum_split_size != 2:
            self.chat_memory_collection=self.repository.update_collection_config(replace(self.chat_memory_collection,branching_factor=3,max_leaf_size=4,minimum_split_size=2))
        # Resolve compatibility for every shared vector segment before services
        # capture the embedding provider.
        self.personal_collection=self._embedding_collection("personal-knowledge",branching_factor=3,max_leaf_size=4,minimum_split_size=2)
        self.context_collection=self._embedding_collection("active-context")
        self.usage=UsageService(
            self.repository,
            self.personal_collection.id,
            self.context_collection.id,
            self.settings.openai_model,
        )
        self.ingestion.embedding=self.embeddings
        self.retrieval.embedding=self.embeddings
        self.memory_agent=MemoryAgent(self.generation); self.labeler=ClusterLabeler(self.generation)
        self.chat_memory=ChatMemoryService(self.chat_memory_collection.id,self.retrieval,self.chat,self.ingestion,self.memory_agent,self.labeler,self.repository)
        self.personal_knowledge=PersonalKnowledgeService(self.personal_collection.id,self.repository,self.vectors,self.embeddings,self.laya,self.generation,self.labeler)
        self.personal_answerer=PersonalAssistantAnswerer(self.generation)
        self.personal_assistant=PersonalAssistantService(self.personal_knowledge,self.personal_answerer)
        self.active_context=ActiveContextService(self.context_collection.id,self.repository,self.vectors,self.embeddings,self.generation,self.settings.context_window_tokens,self.settings.context_retain_tokens)
        self.conversation_history=ConversationHistoryService(self.repository,self.vectors)
        self.chat_tool_router=LayaChatToolRouter(self.laya)
        self.store_current_context_tool=StoreCurrentContextTool(self.active_context,self.personal_knowledge)
        self.context_assistant=ContextFirstAssistant(self.active_context,self.personal_knowledge,self.personal_answerer,self.chat_tool_router,self.store_current_context_tool)

    def _create_openai_client(self, factory):
        if factory is None:
            from openai import OpenAI
            factory = OpenAI
        return factory(api_key=self.settings.openai_api_key)

    def _embedding_collection(self, name: str, **config):
        collection=self.repository.get_or_create_collection(name,embedding_model=self.embeddings.model_id,embedding_dimension=self.embeddings.dimension,**config)
        if collection.embedding_model == self.embeddings.model_id and collection.embedding_dimension == self.embeddings.dimension:
            return collection
        if self.repository.stats(collection.id)["vectors"] == 0:
            return self.repository.update_collection_config(replace(collection,embedding_model=self.embeddings.model_id,embedding_dimension=self.embeddings.dimension))
        # Existing MVP data used deterministic vectors. Keep it readable and make
        # the required rebuild explicit rather than corrupting the vector segment.
        if collection.embedding_model == "deterministic-hash-v1":
            self.embeddings=DeterministicEmbeddingProvider(collection.embedding_dimension)
            self.embedding_status={"mode":"rebuild-required","reason":"Existing deterministic vectors require re-embedding before semantic mode can be enabled"}
            return collection
        raise RuntimeError(f"Collection '{name}' uses {collection.embedding_model}; re-embed it before changing models")
