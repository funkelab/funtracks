from __future__ import annotations

from typing import TYPE_CHECKING

from funtracks.exceptions import InvalidActionError

from ..actions._base import ActionGroup
from .user_add_edge import UserAddEdge
from .user_delete_edge import UserDeleteEdge

if TYPE_CHECKING:
    from funtracks.data_model import Tracks


class UserSwapPredecessors(ActionGroup):
    """Swap the predecessors (incoming edges) of two nodes.

    The nodes do not need to be at the same time point, but both predecessors
    must be earlier in time than both nodes for the swap to be valid.

    Args:
        tracks (Tracks): The tracks to perform the swap on.
        nodes (tuple[Node, Node]): A tuple with two nodes.

    Raises:
        InvalidActionError: If not exactly two nodes are provided, if swapping
            would create invalid edges (predecessor not before node), if both
            nodes have the same predecessor, if neither node has a predecessor, or
            if a node has more than one predecessor (a merge).
    """

    def __init__(
        self,
        tracks: Tracks,
        nodes: tuple[int, int],
    ):
        super().__init__(tracks, actions=[])
        self.tracks: Tracks  # narrow type

        if len(nodes) != 2:
            raise InvalidActionError("You can only swap a pair of two nodes.")

        node1, node2 = nodes
        graph = tracks.graph_solution

        # Find predecessors
        for node in (node1, node2):
            if len(graph.predecessors(node)) > 1:
                raise InvalidActionError(
                    f"Cannot swap predecessors of merge node {node}: it has more than "
                    "one predecessor."
                )
        pred1 = graph.predecessors(node1)[0] if graph.predecessors(node1) else None
        pred2 = graph.predecessors(node2)[0] if graph.predecessors(node2) else None

        # Nothing to swap - raise errors for user feedback
        if pred1 is None and pred2 is None:
            raise InvalidActionError("Cannot swap: neither node has a predecessor.")
        if pred1 == pred2:
            raise InvalidActionError("Cannot swap: both nodes have the same predecessor.")

        # Validate that swapped edges would be valid (predecessors before nodes)
        time1 = tracks.get_time(node1)
        time2 = tracks.get_time(node2)
        if pred1 is not None:
            pred1_time = tracks.get_time(pred1)
            if pred1_time >= time2:
                raise InvalidActionError(
                    f"Cannot swap: predecessor of node {node1} (time {pred1_time}) "
                    f"is not before node {node2} (time {time2})."
                )
        if pred2 is not None:
            pred2_time = tracks.get_time(pred2)
            if pred2_time >= time1:
                raise InvalidActionError(
                    f"Cannot swap: predecessor of node {node2} (time {pred2_time}) "
                    f"is not before node {node1} (time {time1})."
                )

        # Break existing edges
        if pred1 is not None:
            self.actions.append(UserDeleteEdge(tracks, (pred1, node1), _top_level=False))
        if pred2 is not None:
            self.actions.append(UserDeleteEdge(tracks, (pred2, node2), _top_level=False))

        # Create swapped edges
        if pred1 is not None:
            self.actions.append(
                UserAddEdge(tracks, (pred1, node2), force=False, _top_level=False)
            )
        if pred2 is not None:
            self.actions.append(
                UserAddEdge(tracks, (pred2, node1), force=False, _top_level=False)
            )

        self.tracks.action_history.add_new_action(self)
        self.tracks.refresh.emit()
