from __future__ import annotations

from typing import TYPE_CHECKING

from funtracks.exceptions import InvalidActionError

from ..actions._base import ActionGroup
from ._id_updates import delete_edge

if TYPE_CHECKING:
    from funtracks.data_model import Tracks


class UserDeleteEdge(ActionGroup):
    def __init__(
        self,
        tracks: Tracks,
        edge: tuple[int, int],
        _top_level: bool = True,
    ):
        """
        Args:
            tracks (Tracks): The tracks to delete the edge from.
            edge (tuple[int, int]): The edge to delete.
            _top_level (bool): If True, add this action to the history and emit
                refresh. Set to False when used as a sub-action inside a compound
                action. Defaults to True.

        Raises:
            InvalidActionError: If the edge does not exist in the graph.
        """
        super().__init__(tracks, actions=[])
        self.tracks: Tracks  # Narrow type from base class
        if not self.tracks.graph_solution.has_edge(*edge):
            raise InvalidActionError(f"Edge {edge} not in solution, can't remove")

        delete_edge(self.tracks, edge, self.actions)

        if _top_level:
            self.tracks.action_history.add_new_action(self)
            self.tracks.refresh.emit()
