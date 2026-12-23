from app.core.container import Container
from app.services.chat_tools import LayaChatToolRouter, StoreCurrentContextTool
from app.services.context_assistant import ContextFirstAssistant
from app.services.personal_answer import PersonalAssistantAnswerer
from app.services.personal_knowledge import PersonalKnowledgeService
from app.routing.routers import LayaDecisionRouter


class ToolGeneration:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, **_):
        self.prompts.append(prompt)
        if "private personal knowledge tree" in prompt:
            if "concise answers" in prompt:
                return '[{"path":["Preferences","Response style"],"kind":"preference","topic":"Response style","content":"The owner prefers concise answers.","fact_key":"preference:response-style"}]'
            return '[{"path":["Projects","Context Project"],"kind":"project","topic":"Context Project","content":"The owner is building Context Project.","fact_key":"project:context-project"}]'
        return "Answer."


class StubLabeler:
    def label(self, notes, depth):
        return (notes[0]["topic"], f"Knowledge about {notes[0]['topic']}.")


class StoreLaya:
    available = True
    reason = None

    def select_chat_tool(self, message):
        return "store_current_context"


class UnavailableLaya:
    available = False
    reason = "test unavailable"


class AnswerLaya(StoreLaya):
    def select_chat_tool(self, message):
        return "answer_question"


def test_laya_device_alias_normalizes_gpu_to_a_torch_device():
    assert LayaDecisionRouter._resolve_device("cpu") == "cpu"
    assert LayaDecisionRouter._resolve_device("gpu") in {"cuda", "cpu"}


def build_assistant(tmp_path, laya):
    container = Container(str(tmp_path))
    generation = ToolGeneration()
    knowledge = PersonalKnowledgeService(
        container.personal_collection.id,
        container.repository,
        container.vectors,
        container.embeddings,
        laya,
        generation,
        StubLabeler(),
    )
    context = container.active_context
    answerer = PersonalAssistantAnswerer(generation)
    tool_router = LayaChatToolRouter(laya)
    store_tool = StoreCurrentContextTool(context, knowledge)
    return container, context, knowledge, generation, ContextFirstAssistant(context, knowledge, answerer, tool_router, store_tool)


def test_explicit_reference_command_stores_only_prior_user_message_without_syncing_all_history(tmp_path):
    container, context, _, generation, assistant = build_assistant(tmp_path, StoreLaya())
    conversation = context.get_or_create(None)
    context.append(conversation.id, "user", "I collect old facts that should not be stored now.")
    context.append(conversation.id, "user", "I am building Context Project.")
    context.append(conversation.id, "assistant", "Assistant-only content must not become a stored fact.")

    events = list(assistant.stream("Add this information to the tree.", conversation.id))

    assert any(item["event"] == "tool_selected" and item["tool"] == "store_current_context" for item in events)
    assert any(item["event"] == "tree_store_complete" for item in events)
    assert container.repository.current_personal_item(container.personal_collection.id, "project:context-project")
    extraction_prompt = next(prompt for prompt in generation.prompts if "private personal knowledge tree" in prompt)
    assert "USER: I am building Context Project." in extraction_prompt
    assert "old facts" not in extraction_prompt
    assert "ASSISTANT:" not in extraction_prompt
    sync_status = container.repository.conversation_sync_status(conversation.id)
    assert sync_status["last_sequence"] == 0
    assert sync_status["unsynced_count"] > 0


def test_recall_question_never_writes_when_laya_falsely_selects_storage(tmp_path):
    container, context, _, _, assistant = build_assistant(tmp_path, StoreLaya())
    conversation = context.get_or_create(None)

    events = list(assistant.stream("What do you know about me?", conversation.id))

    selection = next(item for item in events if item["event"] == "tool_selected")
    assert selection["tool"] == "answer_question"
    assert selection["laya_tool"] == "store_current_context"
    assert not selection["write_authorized"]
    assert any(item["event"] == "answer_ready" for item in events)
    assert not any(item["event"] == "tree_store_complete" for item in events)
    assert not container.repository.all_personal_items(container.personal_collection.id)


def test_explicit_command_stores_even_when_laya_suggests_answering(tmp_path):
    container, context, _, generation, assistant = build_assistant(tmp_path, AnswerLaya())
    conversation = context.get_or_create(None)

    events = list(assistant.stream("Remember that I prefer concise answers.", conversation.id))

    selection = next(item for item in events if item["event"] == "tool_selected")
    assert selection["tool"] == "store_current_context"
    assert selection["laya_tool"] == "answer_question"
    assert selection["write_authorized"]
    assert any(item["event"] == "tree_store_complete" for item in events)
    assert container.repository.current_personal_item(container.personal_collection.id, "preference:response-style")
    extraction_prompt = next(prompt for prompt in generation.prompts if "private personal knowledge tree" in prompt)
    assert "USER: Remember that I prefer concise answers." in extraction_prompt


def test_reference_command_without_prior_user_information_skips_storage(tmp_path):
    container, context, _, _, assistant = build_assistant(tmp_path, StoreLaya())
    conversation = context.get_or_create(None)

    events = list(assistant.stream("Add this information to the tree.", conversation.id))

    assert any(item["event"] == "tree_store_skipped" for item in events)
    assert not any(item["event"] == "tree_store_complete" for item in events)
    assert not container.repository.all_personal_items(container.personal_collection.id)


def test_explicit_command_can_write_when_laya_is_unavailable(tmp_path):
    container, context, _, _, assistant = build_assistant(tmp_path, UnavailableLaya())
    conversation = context.get_or_create(None)

    events = list(assistant.stream("Remember that I prefer concise answers.", conversation.id))

    selection = next(item for item in events if item["event"] == "tool_selected")
    assert selection["tool"] == "store_current_context"
    assert selection["fallback"]
    assert any(item["event"] == "tree_store_complete" for item in events)
