"""Permanent conversation-history deletion without touching durable personal facts."""
from __future__ import annotations

import numpy as np


class ConversationHistoryService:
    def __init__(self, repository, vector_store):
        self.repository = repository
        self.vector_store = vector_store

    def delete(self, conversation_id: str) -> dict:
        result = self.repository.delete_conversation_history(conversation_id)
        if not result:
            raise KeyError("Conversation not found")
        for collection_id in result["collection_ids"]:
            self._compact_vectors(collection_id)
        return result

    def _compact_vectors(self, collection_id: str) -> None:
        collection = self.repository.get_collection(collection_id)
        if not collection:
            return
        records = list(self.repository.active_vectors(collection_id))
        vectors = (
            self.vector_store.read(collection_id, [record["offset"] for record in records], collection.embedding_dimension)
            if records
            else np.empty((0, collection.embedding_dimension), dtype=np.float32)
        )
        rewrite = self.vector_store.stage_rewrite(collection_id, vectors)
        try:
            offsets = rewrite.commit()
            self.repository.update_vector_offsets(collection_id, dict(zip((record["vector_id"] for record in records), offsets, strict=True)))
        except Exception:
            rewrite.rollback()
            raise
        else:
            rewrite.finalize()
