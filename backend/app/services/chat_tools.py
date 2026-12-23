"""Safe chat-tool routing and narrowly scoped personal-tree storage."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import re


class ChatTool(StrEnum):
    ANSWER_QUESTION = "answer_question"
    STORE_CURRENT_CONTEXT = "store_current_context"


@dataclass(frozen=True)
class ChatToolSelection:
    """The action that will run and the advisory Laya routing result."""

    tool: ChatTool
    laya_tool: ChatTool | None
    write_authorized: bool
    fallback: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class StoreCurrentContextResult:
    completed: bool
    status: str
    source_count: int
    extracted_count: int
    created_nodes: list
    added_item_ids: list[str]
    changed_node_ids: list[str]
    pending_update_ids: list[str]
    source_record_ids: list[str]
    skipped: bool
    tree_updated: bool


class StorageCommandGuard:
    """Authorizes the only chat messages allowed to change durable memory.

    Laya is useful for observability, but a compact deterministic boundary is
    required before any state-changing tool executes.
    """

    _command = re.compile(
        r"^\s*(?:(?:please|kindly)\s+)?(?:(?:can|could|would)\s+you\s+)?"
        r"(?:(?:i\s+(?:want|need)\s+you\s+to)\s+)?"
        r"(?:add|save|store|remember|record|put|keep|update|organize)\b",
        re.IGNORECASE,
    )
    _make_note = re.compile(
        r"^\s*(?:(?:please|kindly)\s+)?(?:(?:can|could|would)\s+you\s+)?make\s+(?:a\s+)?note\b",
        re.IGNORECASE,
    )

    def authorize(self, message: str) -> tuple[bool, str]:
        if self._command.search(message) or self._make_note.search(message):
            return True, "Explicit storage command authorized."
        return False, "No explicit storage command; answering without changing the tree."


class StorageSourceSelector:
    """Selects the command fact or exactly one referenced preceding user turn."""

    _prior_reference = re.compile(r"\b(?:this|that|above|previous|prior|information|context)\b", re.IGNORECASE)
    _direct_fact = re.compile(r"(?:\b(?:i|my|i'm|i am|the user)\b|:\s*\S)", re.IGNORECASE)

    def select(self, records: list[dict], command_record_id: str) -> list[dict]:
        ordered = sorted(records, key=lambda record: record["sequence"])
        command = next((record for record in ordered if record["id"] == command_record_id), None)
        if not command:
            return []
        prior_user = next(
            (
                record
                for record in reversed(ordered)
                if record["sequence"] < command["sequence"] and record["role"] == "user"
            ),
            None,
        )
        references_prior = bool(self._prior_reference.search(command["text"]))
        has_direct_fact = bool(self._direct_fact.search(command["text"]))
        if references_prior and not has_direct_fact:
            return [prior_user] if prior_user else []
        return [command]


class LayaChatToolRouter:
    """Uses Laya as an advisory route while guarding durable writes."""

    def __init__(self, laya, guard: StorageCommandGuard | None = None):
        self.laya = laya
        self.guard = guard or StorageCommandGuard()

    def select(self, message: str) -> ChatToolSelection:
        authorized, authorization_reason = self.guard.authorize(message)
        executed_tool = ChatTool.STORE_CURRENT_CONTEXT if authorized else ChatTool.ANSWER_QUESTION
        if not getattr(self.laya, "available", False):
            unavailable_reason = getattr(self.laya, "reason", "Laya is unavailable")
            return ChatToolSelection(
                executed_tool,
                None,
                authorized,
                True,
                f"{authorization_reason} Laya is unavailable: {unavailable_reason}",
            )
        try:
            laya_tool = ChatTool(self.laya.select_chat_tool(message))
            if laya_tool is not executed_tool:
                authorization_reason += " Laya suggested a different action; the write-safety rule was applied."
            return ChatToolSelection(executed_tool, laya_tool, authorized, False, authorization_reason)
        except Exception as exc:
            return ChatToolSelection(
                executed_tool,
                None,
                authorized,
                True,
                f"{authorization_reason} Laya routing failed: {exc.__class__.__name__}: {exc}",
            )


class StoreCurrentContextTool:
    """Extracts only the explicitly requested user-authored storage source."""

    def __init__(self, context, knowledge, source_selector: StorageSourceSelector | None = None):
        self.context = context
        self.knowledge = knowledge
        self.source_selector = source_selector or StorageSourceSelector()

    def execute(self, conversation_id: str, command_record_id: str) -> StoreCurrentContextResult:
        records = self.context.repository.active_context_records(conversation_id)
        source_records = self.source_selector.select(records, command_record_id)
        source_ids = [record["id"] for record in source_records]
        if not source_records:
            return StoreCurrentContextResult(
                True,
                "No information was stored. Put the fact in this command or in the immediately previous user message.",
                0,
                0,
                [],
                [],
                [],
                [],
                [],
                True,
                False,
            )
        if not self.knowledge.curator.available:
            return StoreCurrentContextResult(
                False,
                "Tree storage needs a configured generation provider to extract durable facts.",
                len(source_records),
                0,
                [],
                [],
                [],
                [],
                source_ids,
                False,
                False,
            )

        source_text = "\n".join(f"USER: {record['text']}" for record in source_records)
        items = self.knowledge.curator.extract(source_text)
        created, added, pending = self.knowledge.persist_items(items, source_text=source_text)
        changed_node_ids = [
            item["node_id"]
            for item_id in added
            if (item := self.knowledge.repository.personal_item(item_id))
        ]
        status = (
            f"Stored {len(added)} fact(s) in the personal tree."
            if added
            else "No new durable information from the requested message needed to be stored."
        )
        if pending:
            status += f" {len(pending)} update(s) need confirmation."
        return StoreCurrentContextResult(
            True,
            status,
            len(source_records),
            len(items),
            created,
            added,
            changed_node_ids,
            pending,
            source_ids,
            False,
            bool(created or added or pending),
        )
