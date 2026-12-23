"""Conversation controller service: parallel evidence retrieval plus live durable memory sync."""
from __future__ import annotations

from collections.abc import Iterator
from app.services.chat_tools import ChatTool, ChatToolSelection


class ContextFirstAssistant:
    def __init__(self, context, knowledge, answerer, tool_router=None, store_context_tool=None):
        self.context, self.knowledge, self.answerer = context, knowledge, answerer
        self.tool_router, self.store_context_tool = tool_router, store_context_tool

    def stream(self, message: str, conversation_id: str | None, top_k: int = 5) -> Iterator[dict]:
        conversation = self.context.get_or_create(conversation_id)
        trace_id = self.context.repository.create_operation_trace(conversation.id, "personal_memory_chat")

        def event(name: str, payload: dict):
            item = {"event": name, "trace_id": trace_id, "conversation_id": conversation.id, **payload}
            self.context.repository.append_operation_trace(trace_id, name, item)
            return item

        try:
            message_record_id, _ = self.context.append(conversation.id, "user", message)
            yield event("context_indexed", {"status": "Added message to the active conversation context"})

            selection = self._select_tool(message)
            yield event("tool_selected", {
                "tool": selection.tool.value,
                "laya_tool": selection.laya_tool.value if selection.laya_tool else None,
                "write_authorized": selection.write_authorized,
                "fallback": selection.fallback,
                "reason": selection.reason,
                "status": selection.reason,
            })
            if selection.tool is ChatTool.STORE_CURRENT_CONTEXT:
                yield from self._store_current_context(conversation.id, message_record_id, event)
            else:
                yield from self._answer_question(message, conversation.id, top_k, event)

            if self.context.needs_rollover(conversation.id):
                yield from self.sync(conversation.id, "rollover", event)
                yield event("rollover_started", {"status": "Context limit reached; retaining the newest working context"})
                result = self.context.rollover(conversation.id,self.knowledge.curator,self.knowledge)
                yield event("profile_summarized", {"profile_summary":result["profile_summary"],"archived_tokens":result["archived_tokens"],"retained_tokens":result["retained_tokens"]})
            conversation = self.context.repository.conversation(conversation.id)
            yield event("context_status", {"active_tokens": conversation.active_tokens, "window_tokens": self.context.window_tokens, "status": "Active context is ready; durable tree updates require an explicit save."})
            self.context.repository.complete_operation_trace(trace_id, "complete")
        except Exception as exc:
            self.context.repository.complete_operation_trace(trace_id, "failed")
            yield event("operation_failed", {"status": "Assistant operation failed", "error_type": exc.__class__.__name__})

    def _select_tool(self, message: str) -> ChatToolSelection:
        if not self.tool_router:
            return ChatToolSelection(ChatTool.ANSWER_QUESTION, None, False, True, "No chat tool router is configured; answering without changing the tree.")
        return self.tool_router.select(message)

    def _answer_question(self, message: str, conversation_id: str, top_k: int, event):
        # Both sources are deliberately searched for every question. Context is
        # useful for recency; the persistent tree makes a new session useful.
        yield event("parallel_retrieval_started", {"status": "Searching active context and personal tree"})
        context_hits, context_sufficient = self.context.search(conversation_id, message)
        yield event("context_checked", {"sufficient": context_sufficient, "hits": self._context_meta(context_hits)})
        tree = self.knowledge.retrieve(message, top_k)
        tree_hits, route = tree.hits, self._labeled_route(tree.steps)
        yield event("laya_route_selected", {
            "selected_node_ids": tree.selected_node_ids, "steps": route, "fallback": tree.fallback,
            "fallback_mode": "semantic" if tree.fallback else None,
            "sources": [{"item_id": hit.item_id, "node_id": hit.node_id, "topic": hit.topic, "score": hit.score} for hit in tree_hits],
        })

        answer = self._answer(message, context_hits, tree_hits)
        self.context.append(conversation_id, "assistant", answer)
        yield event("answer_ready", {
            "answer": answer, "used_context": bool(context_hits), "used_tree": bool(tree_hits),
            "citations": {"context": [hit.segment_id for hit in context_hits], "tree": [hit.item_id for hit in tree_hits]},
        })

    def _store_current_context(self, conversation_id: str, command_record_id: str, event):
        if not self.store_context_tool:
            yield event("tree_store_failed", {"status": "Tree storage is not configured."})
            return
        yield event("tree_store_started", {"status": "Extracting durable facts from the requested user message"})
        result = self.store_context_tool.execute(conversation_id, command_record_id)
        if not result.completed:
            answer = result.status
            self.context.append(conversation_id, "assistant", answer)
            yield event("answer_ready", {"answer": answer, "tool": ChatTool.STORE_CURRENT_CONTEXT.value, "tree_updated": False, "used_context": bool(result.source_count), "used_tree": False, "citations": {"context": [], "tree": []}})
            yield event("tree_store_failed", {"status": result.status})
            return

        if result.skipped:
            self.context.append(conversation_id, "assistant", result.status)
            yield event("answer_ready", {"answer": result.status, "tool": ChatTool.STORE_CURRENT_CONTEXT.value, "tree_updated": False, "used_context": False, "used_tree": False, "citations": {"context": [], "tree": []}})
            yield event("tree_store_skipped", {"status": result.status, "source_record_ids": result.source_record_ids})
            return

        yield event("facts_extracted", {"count": result.extracted_count, "source_count": result.source_count, "source_record_ids": result.source_record_ids})
        for route in self.knowledge.last_routing_events:
            yield event("storage_route_selected", route)
        for node in result.created_nodes:
            yield event("branch_created", {"node_id": node.id, "label": node.label, "parent_id": node.parent_id})

        self.context.append(conversation_id, "assistant", result.status)
        yield event("answer_ready", {"answer": result.status, "tool": ChatTool.STORE_CURRENT_CONTEXT.value, "tree_updated": result.tree_updated, "used_context": bool(result.source_count), "used_tree": False, "citations": {"context": [], "tree": result.added_item_ids}})
        for update_id in result.pending_update_ids:
            yield event("fact_update_pending", {"update_id": update_id, "status": "A conflicting current fact needs confirmation."})
        yield event("tree_store_complete", {
            "status": result.status,
            "created_node_ids": [node.id for node in result.created_nodes],
            "added_item_ids": result.added_item_ids,
            "changed_node_ids": result.changed_node_ids,
            "pending_update_ids": result.pending_update_ids,
            "source_record_ids": result.source_record_ids,
            "tree_updated": result.tree_updated,
        })

    def sync(self, conversation_id: str, reason: str = "manual", emit=None):
        trace_id=self.context.repository.create_operation_trace(conversation_id,"conversation_sync")
        def event(name,payload):
            item={"event":name,"trace_id":trace_id,"conversation_id":conversation_id,**payload};self.context.repository.append_operation_trace(trace_id,name,item);return item
        emit=emit or event
        records=self.context.repository.unsynced_context_records(conversation_id)
        if not records:
            yield emit("memory_sync_complete",{"status":"No unsynced chat content","created_node_ids":[],"added_item_ids":[],"pending_update_ids":[]});self.context.repository.complete_operation_trace(trace_id,"complete");return
        text="\n".join(f"{item['role'].upper()}: {item['text']}" for item in records)
        yield emit("memory_sync_started",{"status":f"Synchronizing {len(records)} unsynced turn(s)"})
        if not self.knowledge.curator.available:
            yield emit("memory_sync_blocked",{"status":"Generation unavailable; chat remains unsynced"});self.context.repository.complete_operation_trace(trace_id,"blocked");return
        yield emit("memory_extracting",{"status":"Extracting complete structured knowledge"})
        items=self.knowledge.curator.extract(text)
        yield emit("facts_extracted",{"count":len(items)})
        created,added,pending=self.knowledge.persist_items(items)
        for route in self.knowledge.last_routing_events: yield emit("storage_route_selected",route)
        for node in created: yield emit("branch_created",{"node_id":node.id,"label":node.label,"parent_id":node.parent_id})
        for update in pending: yield emit("fact_update_pending",{"update_id":update,"status":"A conflicting current fact needs confirmation."})
        self.context.repository.mark_conversation_synced(conversation_id,max(item["sequence"] for item in records))
        yield emit("memory_sync_complete",{"status":f"Synced {len(added)} fact(s)","created_node_ids":[node.id for node in created],"added_item_ids":added,"pending_update_ids":pending})
        self.context.repository.complete_operation_trace(trace_id,"complete")

    @staticmethod
    def _context_meta(hits):
        return [{"segment_id": hit.segment_id, "conversation_id": hit.conversation_id, "role": hit.role, "score": hit.score, "source": "current" if hit.conversation_id else "active"} for hit in hits]

    def _labeled_route(self, steps):
        labels = {node.id: node.label for node in self.knowledge.tree()}
        return [{
            **step, "node_label": labels.get(step["node_id"], step["node_id"]),
            "selected_labels": [labels.get(item, item) for item in step.get("selected", [])],
            "candidates": [{**candidate, "label": labels.get(candidate["node_id"], candidate["node_id"])} for candidate in step.get("candidates", [])],
        } for step in steps]

    def _answer(self, query, context_hits, tree_hits):
        return self.answerer.answer(query, context_hits, tree_hits)
