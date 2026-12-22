import { describe, expect, it } from "vitest";
import { layoutPersonalTree, TREE_LAYOUT, type LayoutTreeNode } from "./tree-layout";

const node = (id: string, parent_id: string | null, label = id): LayoutTreeNode => ({ id, parent_id, label });

const centerX = (id: string, parentId: string | null, positions: Map<string, { x: number }>) =>
  (positions.get(id)?.x || 0) + (parentId ? TREE_LAYOUT.cardWidth : TREE_LAYOUT.rootCardWidth) / 2;

describe("layoutPersonalTree", () => {
  it("centers Profile immediately beneath Current Context", () => {
    const nodes = [node("root", null, "Current Context"), node("profile", "root", "Profile")];
    const positions = layoutPersonalTree(nodes);

    expect(centerX("root", null, positions)).toBe(centerX("profile", "root", positions));
    expect(positions.get("profile")?.y).toBe(positions.get("root")!.y + TREE_LAYOUT.rowPitch);
  });

  it("keeps a single child on its parent's centerline", () => {
    const nodes = [
      node("root", null, "Current Context"),
      node("profile", "root", "Profile"),
      node("projects", "profile", "Projects"),
      node("treemind", "projects", "TreeMind"),
    ];
    const positions = layoutPersonalTree(nodes);

    expect(centerX("projects", "profile", positions)).toBe(centerX("treemind", "projects", positions));
    expect(positions.get("treemind")?.y).toBe(positions.get("projects")!.y + TREE_LAYOUT.rowPitch);
  });

  it("distributes siblings side-by-side below their parent", () => {
    const nodes = [
      node("root", null, "Current Context"),
      node("profile", "root", "Profile"),
      node("projects", "profile", "Projects"),
      node("skills", "profile", "Experience & Skills"),
      node("preferences", "profile", "Preferences"),
    ];
    const positions = layoutPersonalTree(nodes);
    const children = ["skills", "preferences", "projects"].map(id => positions.get(id)!);

    expect(children.every(item => item.y === positions.get("profile")!.y + TREE_LAYOUT.rowPitch)).toBe(true);
    expect(children[0].x).toBeLessThan(children[1].x);
    expect(children[1].x).toBeLessThan(children[2].x);
    expect(centerX("profile", "root", positions)).toBe(
      (centerX("skills", "profile", positions) + centerX("projects", "profile", positions)) / 2,
    );
  });

  it("produces stable positions regardless of API node order", () => {
    const nodes = [
      node("root", null, "Current Context"),
      node("profile", "root", "Profile"),
      node("projects", "profile", "Projects"),
      node("skills", "profile", "Experience & Skills"),
    ];
    const forward = layoutPersonalTree(nodes);
    const reversed = layoutPersonalTree([...nodes].reverse());

    for (const item of nodes) expect(reversed.get(item.id)).toEqual(forward.get(item.id));
  });
});
