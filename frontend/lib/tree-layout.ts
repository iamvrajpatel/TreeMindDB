export type LayoutTreeNode = {
  id: string;
  parent_id: string | null;
  label: string;
};

export type TreePosition = { x: number; y: number };

export const TREE_LAYOUT = {
  cardWidth: 168,
  rootCardWidth: 192,
  leafPitch: 232,
  rowPitch: 168,
  rootTop: 25,
};

type PositionedNode = { center: number; depth: number };

const compareNodes = (left: LayoutTreeNode, right: LayoutTreeNode) =>
  left.label.localeCompare(right.label) || left.id.localeCompare(right.id);

/**
 * Produces a tidy, parent-anchored tree layout. A parent is centered over its
 * children, and a single child shares its parent's centerline.
 */
export function layoutPersonalTree(nodes: LayoutTreeNode[]): Map<string, TreePosition> {
  const byId = new Map(nodes.map(node => [node.id, node]));
  const children = new Map(nodes.map(node => [node.id, [] as LayoutTreeNode[]]));
  const roots: LayoutTreeNode[] = [];

  for (const node of nodes) {
    const parent = node.parent_id ? byId.get(node.parent_id) : undefined;
    if (!parent || parent.id === node.id) {
      roots.push(node);
    } else {
      children.get(parent.id)?.push(node);
    }
  }
  children.forEach(items => items.sort(compareNodes));
  roots.sort(compareNodes);

  const positioned = new Map<string, PositionedNode>();
  const visiting = new Set<string>();
  let nextLeaf = 0;

  const place = (node: LayoutTreeNode, depth: number): PositionedNode => {
    const existing = positioned.get(node.id);
    if (existing) return existing;

    visiting.add(node.id);
    const childPositions = (children.get(node.id) || [])
      .filter(child => !visiting.has(child.id))
      .map(child => place(child, depth + 1));
    visiting.delete(node.id);

    const center = childPositions.length
      ? (childPositions[0].center + childPositions[childPositions.length - 1].center) / 2
      : nextLeaf++ * TREE_LAYOUT.leafPitch;
    const result = { center, depth };
    positioned.set(node.id, result);
    return result;
  };

  for (const root of roots) {
    if (positioned.size) nextLeaf++;
    place(root, 0);
  }
  for (const node of [...nodes].sort(compareNodes)) {
    if (!positioned.has(node.id)) {
      if (positioned.size) nextLeaf++;
      place(node, 0);
    }
  }

  const primaryRoot = roots[0] || [...nodes].sort(compareNodes)[0];
  const anchorCenter = primaryRoot ? positioned.get(primaryRoot.id)?.center || 0 : 0;
  return new Map(
    nodes.map(node => {
      const item = positioned.get(node.id) || { center: anchorCenter, depth: 0 };
      const width = node.parent_id ? TREE_LAYOUT.cardWidth : TREE_LAYOUT.rootCardWidth;
      return [
        node.id,
        {
          x: item.center - anchorCenter - width / 2,
          y: TREE_LAYOUT.rootTop + item.depth * TREE_LAYOUT.rowPitch,
        },
      ];
    }),
  );
}
