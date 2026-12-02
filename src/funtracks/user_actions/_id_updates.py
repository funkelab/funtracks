"""Tracklet and lineage id bookkeeping for adding and removing edges.

A tracklet is a linear chain: the edge ``(u, v)`` is a tracklet boundary if ``u`` is
a division (two or more children) or ``v`` is a merge (two or more parents). A lineage
is a weakly connected component of the solution graph; with merges it can have several
roots.

The helpers here apply the edge change first and then the id updates, so the id
updates see the final topology. Every change is a basic action with an inverse, so an
action group built from them undoes exactly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..actions.add_delete_edge import AddEdge, DeleteEdge
from ..actions.update_track_id import UpdateLineageIDs, UpdateTrackIDs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from funtracks.actions import BasicAction
    from funtracks.data_model import Tracks
    from funtracks.data_model.tracks import Node


def add_edge(tracks: Tracks, edge: tuple[Node, Node], actions: list[BasicAction]) -> None:
    """Add an edge and update the tracklet and lineage ids around it.

    The applied basic actions are appended to ``actions`` one by one, so that an
    action group holding that list can roll them back if a later one fails.
    """

    source, target = edge
    graph = tracks.graph_solution
    old_children = tracks.successors(source)
    old_parents = tracks.predecessors(target)

    actions.append(AddEdge(tracks, edge))

    # Source becomes a division: its existing child starts its own tracklet, unless
    # that child is a merge and has one already.
    if len(old_children) == 1 and graph.in_degree(old_children[0]) == 1:
        actions.append(
            UpdateTrackIDs(tracks, old_children[0], tracks.get_next_track_id())
        )
    # Target becomes a merge: it starts its own tracklet, unless its parent was a
    # division and it has one already.
    if len(old_parents) == 1 and graph.out_degree(old_parents[0]) == 1:
        actions.append(UpdateTrackIDs(tracks, target, tracks.get_next_track_id()))
    # Plain join: the target's tracklet continues the source's.
    if not old_children and not old_parents:
        actions.append(UpdateTrackIDs(tracks, target, tracks.get_track_id(source)))

    # The target's lineage joins the source's.
    lineage_key = tracks.features.lineage_key
    if lineage_key in tracks.features:
        source_lineage = tracks.get_lineage_id(source)
        target_lineage = tracks.get_lineage_id(target)
        if source_lineage != target_lineage:
            nodes = tracks.track_annotator.lineage_id_to_nodes.get(target_lineage, [])
            actions.append(UpdateLineageIDs(tracks, list(nodes), source_lineage))


def delete_edge(
    tracks: Tracks, edge: tuple[Node, Node], actions: list[BasicAction]
) -> None:
    """Delete an edge and update the tracklet and lineage ids around it.

    The applied basic actions are appended to ``actions``, see :func:`add_edge`.
    """

    source, target = edge
    out_degree = len(tracks.successors(source))
    in_degree = len(tracks.predecessors(target))

    actions.append(DeleteEdge(tracks, edge))
    rejoin_after_removal(tracks, [source], [target], actions)
    # The target shared the source's tracklet: it now starts a new one.
    if out_degree == 1 and in_degree == 1:
        actions.append(UpdateTrackIDs(tracks, target, tracks.get_next_track_id()))
    split_lineages(tracks, [source, target], actions)


def rejoin_after_removal(
    tracks: Tracks,
    sources: Sequence[Node],
    targets: Sequence[Node],
    actions: list[BasicAction],
) -> None:
    """Merge tracklets across edges that stopped being a tracklet boundary.

    Call after removing edges out of ``sources`` and into ``targets``. A source left
    with one child continues into it if that child has one parent. A target left with
    one parent continues from it if that parent has one child. Nodes that did not
    cross a degree of two are left alone, since nothing changed for them.
    """

    graph = tracks.graph_solution
    rejoined: set[tuple[Node, Node]] = set()
    candidates = []
    for source in sources:
        children = tracks.successors(source)
        if len(children) == 1:
            candidates.append((source, children[0]))
    for target in targets:
        parents = tracks.predecessors(target)
        if len(parents) == 1:
            candidates.append((parents[0], target))
    for parent, child in candidates:
        if (parent, child) in rejoined:
            continue
        if graph.out_degree(parent) != 1 or graph.in_degree(child) != 1:
            continue
        parent_id = tracks.get_track_id(parent)
        if tracks.get_track_id(child) != parent_id:
            actions.append(UpdateTrackIDs(tracks, child, parent_id))
        rejoined.add((parent, child))


def split_lineages(
    tracks: Tracks, seeds: Sequence[Node], actions: list[BasicAction]
) -> None:
    """Give each component a lineage id of its own after removing edges or a node.

    ``seeds`` are the nodes that were connected through the removed elements, so all
    of them carry one lineage id. The component of the first seed keeps that id; every
    other component gets a new lineage id. A breadth first search runs from each other
    seed and stops as soon as it reaches a node known to be in the first seed's
    component, so a removal that does not split anything stays cheap, and one that does
    costs about the size of the part split off.
    """

    lineage_key = tracks.features.lineage_key
    seeds = [
        seed for seed in dict.fromkeys(seeds) if tracks.graph_solution.has_node(seed)
    ]
    if lineage_key not in tracks.features or len(seeds) < 2:
        return

    graph = tracks.graph_solution
    connected = {seeds[0]}  # seeds known to be in the first seed's component
    relabeled: set[Node] = set()
    for seed in seeds[1:]:
        if seed in relabeled or seed in connected:
            continue
        visited = {seed}
        frontier = [seed]
        reached_first = False
        while frontier and not reached_first:
            next_frontier = []
            for node in frontier:
                for neighbor in (*graph.successors(node), *graph.predecessors(node)):
                    if neighbor in connected:
                        reached_first = True
                        break
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
                if reached_first:
                    break
            frontier = next_frontier
        if reached_first:
            connected.update(node for node in visited if node in seeds)
        else:
            # A component of its own: it may hold other seeds, which share its new id.
            actions.append(
                UpdateLineageIDs(tracks, list(visited), tracks.get_next_lineage_id())
            )
            relabeled |= visited
