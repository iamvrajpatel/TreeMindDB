from app.core.container import Container
from app.services.conversation_history import ConversationHistoryService


class StubLabeler:
    def label(self, notes, depth):
        return (notes[0]["topic"], f"Knowledge about {notes[0]['topic']}.")


def test_delete_conversation_removes_its_history_and_linked_documents_but_keeps_facts(tmp_path):
    container = Container(str(tmp_path))
    context = container.active_context
    conversation = context.get_or_create(None)
    other = context.get_or_create(None)
    context.append(conversation.id, "user", "Conversation-only message.")
    context.append(conversation.id, "assistant", "Conversation-only response.")
    context.append(other.id, "user", "Other conversation remains.")
    trace_id = container.repository.create_operation_trace(conversation.id, "personal_memory_chat")
    source_id = container.personal_knowledge.persist_source("Linked source document.", "linked.txt", conversation.id)
    container.personal_knowledge.persist_items([{
        "path": ["Projects", "Retained Project"],
        "kind": "project",
        "topic": "Retained Project",
        "content": "Retained Project remains in the personal tree.",
        "fact_key": "project:retained-project",
    }], source_document_id=source_id, source_text="Linked source document.")

    result = ConversationHistoryService(container.repository, container.vectors).delete(conversation.id)

    assert result["deleted_segments"] == 2
    assert source_id in result["deleted_document_ids"]
    assert container.repository.conversation(conversation.id) is None
    assert container.repository.conversation(other.id)
    assert not container.repository.operation_trace(trace_id)
    assert not container.repository.conn.execute("SELECT 1 FROM documents WHERE id=?", (source_id,)).fetchone()
    item = container.repository.current_personal_item(container.personal_collection.id, "project:retained-project")
    assert item and item["source_document_id"] is None
    remaining = container.repository.active_context_records(other.id)
    assert len(remaining) == 1 and remaining[0]["text"] == "Other conversation remains."
