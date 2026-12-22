"""Position reconciliation for LLM-edited workflows.

`save_workflow` re-parses LLM-authored TypeScript into workflow JSON,
but the parser deliberately ignores positions (LLMs place nodes
poorly, and the authoring surface stays tighter without coordinates).
This module fills them back in by matching the newly-parsed nodes
against the previously-stored workflow:

    1. Named match:   (type, data.name) — most reliable
    2. Unnamed match: (type, nth-occurrence-in-order) — best effort
    3. Renamed match: the only node of a type left on both sides
    4. New nodes:     placed adjacent to their first incoming neighbor
                      (src.x + 400, src.y + 200), or (0, 0) if orphan

The same pairing (`pair_nodes`) tells a save which stored secret belongs
to which node.

The UI has a proper dagre-based re-layout button
(`ui/src/app/workflow/[workflowId]/utils/layoutNodes.ts`) users can
invoke when they want a clean pass. This module only aims to avoid
all-nodes-at-origin after a save.
"""

from __future__ import annotations

from typing import Any

_DEFAULT_POSITION: dict[str, float] = {"x": 0.0, "y": 0.0}
# Horizontal / vertical offset for newly-introduced nodes relative to
# their first incoming neighbor. Chosen to roughly match the UI layout's
# node spacing without overlapping the neighbor's card.
_NEW_NODE_DX: float = 400.0
_NEW_NODE_DY: float = 200.0


def pair_nodes(
    new_wf: dict[str, Any],
    previous_wf: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Return {new node id: previous node} for the nodes of `new_wf`
    that continue a node of `previous_wf`. A previous node pairs at
    most once."""
    named: dict[tuple[str, str], list[dict[str, Any]]] = {}
    unnamed: dict[str, list[dict[str, Any]]] = {}

    for n in (previous_wf or {}).get("nodes") or []:
        t, name = _type_and_name(n)
        if name:
            named.setdefault((t, name), []).append(n)
        else:
            unnamed.setdefault(t, []).append(n)

    pairs: dict[str, dict[str, Any]] = {}
    unpaired: list[dict[str, Any]] = []

    for node in new_wf.get("nodes") or []:
        t, name = _type_and_name(node)
        queue = named.get((t, name)) or unnamed.get(t)
        if queue:
            pairs[node["id"]] = queue.pop(0)
        else:
            unpaired.append(node)

    left = [n for queue in (*named.values(), *unnamed.values()) for n in queue]
    pairs.update(_pair_lone_of_type(unpaired, left))
    return pairs


def _pair_lone_of_type(
    new_nodes: list[dict[str, Any]],
    previous_nodes: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Pair a renamed node: the only unpaired new node of a type with
    the only unpaired previous node of that type."""
    previous_by_type = _group_by_type(previous_nodes)
    return {
        nodes[0]["id"]: previous_by_type[t][0]
        for t, nodes in _group_by_type(new_nodes).items()
        if len(nodes) == 1 and len(previous_by_type.get(t, [])) == 1
    }


def _group_by_type(
    nodes: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for node in nodes:
        groups.setdefault(node.get("type") or "", []).append(node)
    return groups


def _type_and_name(node: dict[str, Any]) -> tuple[str, str]:
    name = ((node.get("data") or {}).get("name") or "").strip()
    return node.get("type") or "", name


def reconcile_positions(
    new_wf: dict[str, Any],
    previous_wf: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return `new_wf` with positions filled from `previous_wf` where
    node identity matches, and approximate positions for genuinely new
    nodes. Mutates and returns the same dict (callers typically want
    the mutation)."""
    pairs = pair_nodes(new_wf, previous_wf)
    for node in new_wf.get("nodes") or []:
        previous = pairs.get(node["id"])
        if previous is not None:
            node["position"] = dict(previous.get("position") or _DEFAULT_POSITION)

    _place_new_nodes(new_wf)
    return new_wf


def _place_new_nodes(wf: dict[str, Any]) -> None:
    """For nodes still at (0, 0) — i.e. unmatched by any previous
    node — pick a position adjacent to the first incoming neighbor.
    Runs after named/unnamed matching so only genuinely-new nodes are
    affected."""
    nodes = wf.get("nodes") or []
    if not nodes:
        return
    id_to_node = {n["id"]: n for n in nodes}
    edges = wf.get("edges") or []

    for node in nodes:
        pos = node.get("position") or {}
        if pos.get("x") or pos.get("y"):
            continue  # already has a non-origin position
        src_id = next(
            (e["source"] for e in edges if e.get("target") == node["id"]),
            None,
        )
        if src_id and src_id in id_to_node:
            src_pos = id_to_node[src_id].get("position") or dict(_DEFAULT_POSITION)
            node["position"] = {
                "x": float(src_pos.get("x", 0.0)) + _NEW_NODE_DX,
                "y": float(src_pos.get("y", 0.0)) + _NEW_NODE_DY,
            }
        # Leaves truly orphan new nodes at (0, 0). The UI's re-layout
        # pass will pull them into the graph on next edit.
