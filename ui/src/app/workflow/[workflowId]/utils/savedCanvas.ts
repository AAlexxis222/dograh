import type { FlowEdge, FlowNode } from "@/components/flow/types";
import { isDeepEqual } from "@/lib/workflowConfigurationLeaves";

import { normalizeEdge, normalizeNode } from "./workflowVersionDiff";

interface Canvas {
    nodes: FlowNode[];
    edges: FlowEdge[];
}

// Selecting, measuring or marking a node replaces its object without editing it;
// moving it is an edit, although the version diff leaves positions out.
const isSameNode = (a: FlowNode, b: FlowNode) =>
    isDeepEqual(a.position, b.position) && isDeepEqual(normalizeNode(a), normalizeNode(b));

const isSameCanvas = (a: Canvas, b: Canvas) =>
    a.nodes.length === b.nodes.length
    && a.edges.length === b.edges.length
    && a.nodes.every((node, index) => isSameNode(node, b.nodes[index]))
    && a.edges.every((edge, index) => isDeepEqual(normalizeEdge(edge), normalizeEdge(b.edges[index])));

/**
 * What the canvas becomes when the save of `sent` answers with `saved`.
 *
 * The server is the source of truth: it mints values such as a missing
 * trigger_path. An edit made while the request was in flight is not in its
 * answer, though, so then the canvas and its unsaved-changes flag stay, and only
 * the nodes nobody touched since take the server's data.
 */
export function canvasAfterSave(
    current: Canvas & { isDirty: boolean; historyIndex: number },
    sent: Canvas,
    saved: Partial<Canvas> | undefined,
): Partial<Canvas & { isDirty: boolean }> {
    // An editor opened again since the send may show an older definition, but
    // holds no edit: without one the answer is the newest canvas.
    const hasEdits = current.isDirty || current.historyIndex > 0;
    if (!hasEdits || isSameCanvas(current, sent)) {
        return { nodes: saved?.nodes ?? current.nodes, edges: saved?.edges ?? current.edges, isDirty: false };
    }
    const sentNodes = new Map(sent.nodes.map((node) => [node.id, node]));
    const savedNodes = new Map(saved?.nodes?.map((node) => [node.id, node]));
    return {
        nodes: current.nodes.map((node) => {
            const before = sentNodes.get(node.id);
            const after = savedNodes.get(node.id);
            return before && after && isSameNode(node, before) ? { ...node, data: after.data } : node;
        }),
    };
}
