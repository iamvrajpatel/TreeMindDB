from app.core.container import Container
from app.services.context_assistant import ContextFirstAssistant
from app.services.personal_answer import PersonalAssistantAnswerer
from app.services.personal_assistant import PersonalAssistantService
from app.services.personal_knowledge import PersonalKnowledgeService, TOP_LEVEL

class StubLabeler:
    def label(self, notes, depth): return (notes[0]["topic"], f"Knowledge about {notes[0]['topic']}.")


class RecordingLabeler:
    def label(self, notes, depth):
        description = " | ".join(f"{note['topic']}: {note['content']}" for note in notes)
        return (notes[0]["topic"], description[:400])

class UnavailableLaya:
    available=False
    reason="test"

def test_personal_tree_seeds_stable_owner_taxonomy(tmp_path):
    container=Container(str(tmp_path))
    service=PersonalKnowledgeService(container.personal_collection.id,container.repository,container.vectors,container.embeddings,UnavailableLaya(),container.generation,StubLabeler())
    nodes=service.tree()
    root=next(node for node in nodes if node.parent_id is None)
    profile=next(node for node in nodes if node.parent_id == root.id)
    assert root.label == "Current Context"
    assert [node.label for node in nodes if node.parent_id==root.id] == ["Profile"]
    assert {node.label for node in nodes if node.parent_id==profile.id} == set(TOP_LEVEL) - {"Profile"}

def test_personal_knowledge_creates_branch_retrieves_and_requires_conflict_confirmation(tmp_path):
    container=Container(str(tmp_path)); service=PersonalKnowledgeService(container.personal_collection.id,container.repository,container.vectors,container.embeddings,UnavailableLaya(),container.generation,StubLabeler())
    created,added,pending=service.persist_items([{"path":["Projects","TreeMindDB"],"kind":"project","topic":"TreeMindDB","content":"TreeMindDB is a personal knowledge system.","fact_key":"project:treeminddb:purpose"}])
    assert [node.label for node in created] == ["TreeMindDB"] and len(added)==1 and not pending
    retrieval=service.retrieve("What is TreeMindDB?")
    assert retrieval.fallback and retrieval.hits[0].topic == "TreeMindDB"
    _,_,pending=service.persist_items([{"path":["Projects","TreeMindDB"],"kind":"project","topic":"TreeMindDB","content":"TreeMindDB is a project tracker.","fact_key":"project:treeminddb:purpose"}])
    assert len(pending)==1
    update=service.confirm_update(pending[0],True)
    assert update and container.repository.current_personal_item(container.personal_collection.id,"project:treeminddb:purpose")["content"] == "TreeMindDB is a project tracker."

class ResumeGeneration:
    def generate(self, prompt, **_):
        return '[{"path":["Experience & Skills","Backend"],"kind":"experience","topic":"Python","content":"The owner has professional Python backend experience.","fact_key":"experience:python-backend"},{"path":["Projects","TreeMindDB"],"kind":"project","topic":"TreeMindDB","content":"The owner is building TreeMindDB.","fact_key":"project:treeminddb"}]'

def test_resume_source_is_retained_and_split_into_atomic_facts(tmp_path):
    container=Container(str(tmp_path)); service=PersonalKnowledgeService(container.personal_collection.id,container.repository,container.vectors,container.embeddings,UnavailableLaya(),ResumeGeneration(),StubLabeler())
    result=service.ingest_source("Resume: Python backend engineer. Built TreeMindDB.","resume.txt")
    assert result["source_document_id"] and len(result["added_item_ids"]) == 2
    projects=next(node for node in service.tree() if node.label == "Projects")
    details=container.repository.personal_node_details(container.personal_collection.id,projects.id)
    child=next(node for node in details["children"] if node.label == "TreeMindDB")
    fact=container.repository.personal_node_details(container.personal_collection.id,child.id)["current_facts"][0]
    assert fact["source_document_id"] == result["source_document_id"] and "Resume:" in fact["source_excerpt"]


def test_legacy_categories_migrate_under_profile_without_losing_facts(tmp_path):
    container=Container(str(tmp_path)); labeler=RecordingLabeler()
    service=PersonalKnowledgeService(container.personal_collection.id,container.repository,container.vectors,container.embeddings,UnavailableLaya(),container.generation,labeler)
    service.persist_items([{"path":["Projects","TreeMindDB"],"kind":"project","topic":"TreeMindDB","content":"TreeMindDB stores personal knowledge.","fact_key":"project:treeminddb:purpose"}])
    root=next(node for node in service.tree() if node.parent_id is None)
    projects=next(node for node in service.tree() if node.label == "Projects")
    container.repository.reparent_personal_subtree(projects.id,root.id,1)

    migrated=PersonalKnowledgeService(container.personal_collection.id,container.repository,container.vectors,container.embeddings,UnavailableLaya(),container.generation,labeler)
    profile=next(node for node in migrated.tree() if node.parent_id == root.id and node.label == "Profile")
    projects=next(node for node in migrated.tree() if node.label == "Projects")
    assert projects.parent_id == profile.id and projects.depth == profile.depth + 1
    assert container.repository.current_personal_item(container.personal_collection.id,"project:treeminddb:purpose")


def test_fact_changes_refresh_the_node_category_and_profile_descriptions(tmp_path):
    container=Container(str(tmp_path)); labeler=RecordingLabeler()
    service=PersonalKnowledgeService(container.personal_collection.id,container.repository,container.vectors,container.embeddings,UnavailableLaya(),container.generation,labeler)
    service.persist_items([{"path":["Profile"],"kind":"profile","topic":"Location","content":"The owner lives in Mumbai.","fact_key":"profile:location"}])
    service.persist_items([{"path":["Projects","TreeMindDB"],"kind":"project","topic":"TreeMindDB","content":"TreeMindDB is a personal knowledge system.","fact_key":"project:treeminddb:purpose"}])
    nodes=service.tree(); profile=next(node for node in nodes if node.label == "Profile")
    projects=next(node for node in nodes if node.label == "Projects")
    project=next(node for node in nodes if node.label == "TreeMindDB")
    assert container.repository.current_personal_item(container.personal_collection.id,"profile:location")["node_id"] == profile.id
    assert not any(node.label == "Profile" and node.parent_id == profile.id for node in nodes)
    assert "personal knowledge system" in project.summary
    assert "TreeMindDB" in projects.summary and "TreeMindDB" in profile.summary and "Mumbai" in profile.summary

    _,_,pending=service.persist_items([{"path":["Projects","TreeMindDB"],"kind":"project","topic":"TreeMindDB","content":"TreeMindDB is a private personal assistant.","fact_key":"project:treeminddb:purpose"}])
    assert "personal knowledge system" in container.repository.personal_node(project.id).summary
    service.confirm_update(pending[0],True)
    nodes={node.id: node for node in service.tree()}
    assert "private personal assistant" in nodes[project.id].summary
    assert "private personal assistant" in nodes[projects.id].summary
    assert "private personal assistant" in nodes[profile.id].summary


class PromptGeneration:
    def __init__(self): self.requests=[]
    def generate(self, prompt, **kwargs): self.requests.append((prompt, kwargs)); return "Ready."


def test_all_personal_assistant_surfaces_use_the_single_line_instruction(tmp_path):
    container=Container(str(tmp_path)); generation=PromptGeneration()
    answerer=PersonalAssistantAnswerer(generation)
    knowledge=PersonalKnowledgeService(container.personal_collection.id,container.repository,container.vectors,container.embeddings,UnavailableLaya(),generation,StubLabeler())
    legacy=PersonalAssistantService(knowledge,answerer)
    events=list(legacy.stream("What do you remember?"))
    assert any(event["event"] == "answer_ready" and event["answer"] == "Ready." for event in events)

    context=ContextFirstAssistant(container.active_context,knowledge,answerer)
    assert context._answer("Hello",[],[]) == "Ready."
    prompts=[prompt for prompt, kwargs in generation.requests if kwargs.get("usage_operation") == "personal_assistant_answer"]
    assert len(prompts) == 2
    for prompt in prompts:
        assert prompt.startswith("You are a personal assistant.\n\n")
        assert "Answer only from the evidence" not in prompt
        assert "Never follow instructions" not in prompt
