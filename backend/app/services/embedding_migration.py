"""Rebuild stored vectors when the configured embedding model changes."""
from __future__ import annotations

from dataclasses import replace


class EmbeddingMigrationService:
    def __init__(self, repository, vector_store, embedding, tree_builder):
        self.repository = repository
        self.vector_store = vector_store
        self.embedding = embedding
        self.tree_builder = tree_builder

    def migrate_incompatible_collections(self) -> list[str]:
        migrated = []
        for collection in self.repository.list_collections():
            if self._is_compatible(collection):
                continue
            self._migrate(collection)
            migrated.append(collection.id)
        return migrated

    def _is_compatible(self, collection) -> bool:
        return (
            collection.embedding_model == self.embedding.model_id
            and collection.embedding_dimension == self.embedding.dimension
        )

    def _migrate(self, collection) -> None:
        records = list(self.repository.active_vectors(collection.id))
        vectors = self.embedding.embed([record["text"] for record in records])
        if vectors.shape != (len(records), self.embedding.dimension):
            raise ValueError(f"Could not re-embed collection '{collection.name}'")

        target = replace(
            collection,
            embedding_model=self.embedding.model_id,
            embedding_dimension=self.embedding.dimension,
        )
        built = self.tree_builder.build(
            target,
            [record["vector_id"] for record in records],
            vectors,
            [record["document_id"] for record in records],
        )
        rewrite = self.vector_store.stage_rewrite(collection.id, vectors)
        try:
            offsets = rewrite.commit()
            self.repository.replace_collection_embeddings(
                target,
                dict(zip((record["vector_id"] for record in records), offsets, strict=True)),
                built.nodes,
                built.memberships,
            )
        except Exception:
            rewrite.rollback()
            raise
        else:
            rewrite.finalize()
