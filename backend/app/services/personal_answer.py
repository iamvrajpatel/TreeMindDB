"""Shared answer generation for TreeMind's personal-assistant surfaces."""
from __future__ import annotations

from app.rag.generation import UnavailableGenerationProvider


class PersonalAssistantAnswerer:
    """Builds the deliberately minimal prompt requested for the personal assistant."""

    instruction = "You are a personal assistant."

    def __init__(self, generation):
        self.generation = generation

    def answer(self, query: str, context_hits, tree_hits) -> str:
        if isinstance(self.generation, UnavailableGenerationProvider):
            evidence = [f"{hit.topic}: {hit.content}" for hit in tree_hits]
            return "Generation is unavailable. Retrieved evidence: " + (
                "; ".join(evidence) if evidence else "no matching evidence."
            )
        try:
            return self.generation.generate(
                self.build_prompt(query, context_hits, tree_hits),
                usage_category="chat_response",
                usage_operation="personal_assistant_answer",
            )
        except Exception as exc:
            return f"Local model generation failed: {exc.__class__.__name__}."

    def build_prompt(self, query: str, context_hits, tree_hits) -> str:
        context = "\n".join(
            f"[ACTIVE {hit.role}] {hit.text}" for hit in context_hits[:10]
        ) or "No matching active context."
        tree = "\n".join(
            f"[TREE {hit.item_id}] {hit.topic}: {hit.content}" for hit in tree_hits[:8]
        ) or "No matching persistent knowledge."
        return "\n\n".join(
            (
                self.instruction,
                f"Active context:\n{context}",
                f"Personal tree:\n{tree}",
                f"User:\n{query}",
            )
        )
