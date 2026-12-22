"""Personal-tree lifecycle and description maintenance services."""
from __future__ import annotations

from collections.abc import Iterable


ROOT_LABEL = "Current Context"
PROFILE_LABEL = "Profile"
ROOT_DESCRIPTION = "The shared active personal-assistant context window."
PROFILE_DESCRIPTION = "A consolidated profile of the owner's enduring personal information."


class PersonalNodeDescriptionRefresher:
    """Refreshes changed personal nodes and their non-root ancestors bottom-up."""

    def __init__(self, collection_id, repository, labeler):
        self.collection_id = collection_id
        self.repository = repository
        self.labeler = labeler

    def refresh(self, changed_node_ids: Iterable[str]) -> None:
        nodes = {node.id: node for node in self.repository.personal_nodes(self.collection_id)}
        affected = set()
        for node_id in changed_node_ids:
            node = nodes.get(node_id)
            while node and node.parent_id is not None:
                affected.add(node.id)
                node = nodes.get(node.parent_id)

        for node in sorted((nodes[node_id] for node_id in affected), key=lambda item: item.depth, reverse=True):
            notes = self._notes_for(node)
            if not notes:
                continue
            _, description = self.labeler.label(notes, node.depth)
            self.repository.update_personal_node_summary(node.id, description)

    def refresh_all(self) -> None:
        self.refresh(node.id for node in self.repository.personal_nodes(self.collection_id) if node.parent_id)

    def _notes_for(self, node) -> list[dict[str, str]]:
        facts = self.repository.personal_items_for_nodes(self.collection_id, [node.id])
        notes = list(
            {"topic": child.label, "content": child.summary}
            for child in self.repository.personal_children(self.collection_id, node.id)
            if child.summary.strip()
        )
        notes.extend({"topic": fact["topic"], "content": fact["content"]} for fact in facts)
        return notes


class PersonalTreeLifecycle:
    """Creates and idempotently migrates the required root/profile hierarchy."""

    def __init__(self, collection_id, repository, category_descriptions: dict[str, str]):
        self.collection_id = collection_id
        self.repository = repository
        self.category_descriptions = category_descriptions

    def ensure(self) -> bool:
        changed = False
        root = self._ensure_root()
        profile, profile_changed = self._ensure_profile(root)
        changed = profile_changed
        changed = bool(self.repository.move_personal_node_references(root.id, profile.id)) or changed

        # Older databases placed category branches directly below the context root.
        for child in list(self.repository.personal_children(self.collection_id, root.id)):
            if child.id == profile.id:
                continue
            existing = self._child_named(profile.id, child.label)
            if existing:
                self._merge_node(child, existing)
            else:
                self.repository.reparent_personal_subtree(child.id, profile.id, profile.depth + 1)
            changed = True

        for label, description in self.category_descriptions.items():
            if not self._child_named(profile.id, label):
                self.repository.create_personal_node(
                    self.collection_id,
                    profile.id,
                    label,
                    description,
                    profile.depth + 1,
                    "branch",
                )
                changed = True

        if changed:
            self.repository.update_personal_node_summary(root.id, ROOT_DESCRIPTION)
        return changed

    def _ensure_root(self):
        roots = [node for node in self.repository.personal_nodes(self.collection_id) if node.parent_id is None]
        root = next((node for node in roots if node.label.casefold() == ROOT_LABEL.casefold()), None)
        if root:
            return root

        root = self.repository.create_personal_node(
            self.collection_id, None, ROOT_LABEL, ROOT_DESCRIPTION, 0, "context_root"
        )
        for legacy_root in roots:
            self.repository.move_personal_node_references(legacy_root.id, root.id)
            for child in self.repository.personal_children(self.collection_id, legacy_root.id):
                self.repository.reparent_personal_subtree(child.id, root.id, 1)
            self.repository.delete_personal_node(legacy_root.id)
        return root

    def _ensure_profile(self, root):
        profiles = [
            node
            for node in self.repository.personal_children(self.collection_id, root.id)
            if node.label.casefold() == PROFILE_LABEL.casefold()
        ]
        if not profiles:
            return (
                self.repository.create_personal_node(
                    self.collection_id, root.id, PROFILE_LABEL, PROFILE_DESCRIPTION, root.depth + 1, "profile"
                ),
                True,
            )

        profile = profiles[0]
        changed = False
        for duplicate in profiles[1:]:
            self._merge_node(duplicate, profile)
            changed = True
        return profile, changed

    def _merge_node(self, source, target) -> None:
        self.repository.move_personal_node_references(source.id, target.id)
        for child in list(self.repository.personal_children(self.collection_id, source.id)):
            existing = self._child_named(target.id, child.label)
            if existing:
                self._merge_node(child, existing)
            else:
                self.repository.reparent_personal_subtree(child.id, target.id, target.depth + 1)
        self.repository.delete_personal_node(source.id)

    def _child_named(self, parent_id: str, label: str):
        return next(
            (
                node
                for node in self.repository.personal_children(self.collection_id, parent_id)
                if node.label.casefold() == label.casefold()
            ),
            None,
        )
