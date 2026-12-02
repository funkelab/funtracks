from __future__ import annotations

from typing import TYPE_CHECKING

from funtracks.exceptions import InvalidActionError

from ..actions._base import ActionGroup
from ..actions.add_delete_edge import AddEdge, DeleteEdge
from ..actions.add_delete_node import DeleteNode
from ._id_updates import rejoin_after_removal, split_lineages

if TYPE_CHECKING:
    from funtracks.data_model import Tracks


class UserDeleteNode(ActionGroup):
    def __init__(
        self,
        tracks: Tracks,
        node: int,
        _top_level: bool = True,
    ):
        """
        Args:
            tracks (Tracks): The tracks to delete the node from.
            node (int): The node id to delete.
            _top_level (bool): If True, add this action to the history and emit
                refresh. Set to False when used as a sub-action inside a compound
                action. Defaults to True.

        Raises:
            InvalidActionError: If the node is not in the solution graph.
        """
        super().__init__(tracks, actions=[])
        self.tracks: Tracks  # Narrow type from base class
        # Only nodes in the solution can be deleted. A soft-deleted node still lives
        # in graph_full, so guarding on graph_solution is what distinguishes "already
        # deleted" from "never existed" — both are invalid here. Without this, the
        # topology queries below raise a bare KeyError from the view's id mapping.
        if not self.tracks.graph_solution.has_node(node):
            raise InvalidActionError(f"Node {node} not in solution, can't remove")

        parents = self.tracks.predecessors(node)
        children = self.tracks.successors(node)
        # The neighbors in the node's own tracklet, to reconnect with a skip edge
        track_pred, track_succ = None, None
        track_id = self.tracks.get_track_id(node)
        if track_id is not None:
            time = self.tracks.get_time(node)
            track_pred, track_succ = self.tracks.get_track_neighbors(track_id, time)

        # delete adjacent edges and the node itself
        for pred in parents:
            self.actions.append(DeleteEdge(tracks, (pred, node)))
        for succ in children:
            self.actions.append(DeleteEdge(tracks, (node, succ)))
        # connect child and parent in track, if applicable
        if track_pred is not None and track_succ is not None:
            self.actions.append(AddEdge(tracks, (track_pred, track_succ)))
        self.actions.append(DeleteNode(tracks, node))

        # A parent left with one child, or a child left with one parent, may now
        # continue a neighboring tracklet
        rejoin_after_removal(self.tracks, parents, children, self.actions)
        # The neighbors may have fallen apart into several lineages
        split_lineages(self.tracks, [*parents, *children], self.actions)

        if _top_level:
            self.tracks.action_history.add_new_action(self)
            self.tracks.refresh.emit()
