from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from funtracks.exceptions import InvalidActionError

from ..actions._base import ActionGroup
from .user_add_edge import UserAddEdge
from .user_delete_edge import UserDeleteEdge

if TYPE_CHECKING:
    from collections.abc import Sequence

    from funtracks.data_model import Tracks


class UserSetDivision(ActionGroup):
    """Toggle a division between a parent node and two or more child nodes.

    At least three nodes must be provided, and exactly one of them must be earlier
    in time than all others. That node is the parent, the others are the children.
    More than two children require ``tracks.max_children`` to allow them.

    If all division edges already exist, they are broken: the parent is left as a
    track endpoint and all children become the start of a new track. Otherwise the
    division is made: any conflicting edges are deleted first, and the missing
    parent -> child edges are added. Other out edges of the parent always conflict,
    so that the parent ends up with exactly the given children. Other in edges of a
    child conflict only if keeping them as a merge would exceed
    ``tracks.max_parents``.

    Since making and breaking a division are each other's inverse, undoing this
    action restores the previous state either way.

    Args:
        tracks (Tracks): The tracks to set the division on.
        nodes (Sequence[int]): The parent and children of the division, in any
            order.
        _top_level (bool): If True, add this action to the history and emit refresh.
            Set to False when used as a sub-action inside a compound action.
            Defaults to True.

    Raises:
        InvalidActionError: If fewer than three distinct nodes are provided, if
            there is no unique earliest node among them, or if there are more children
            than ``tracks.max_children`` allows.
    """

    def __init__(
        self,
        tracks: Tracks,
        nodes: Sequence[int],
        _top_level: bool = True,
    ):
        super().__init__(tracks, actions=[])
        self.tracks: Tracks  # Narrow type from base class

        nodes = list(dict.fromkeys(nodes))  # de-duplicate, keep order
        if len(nodes) < 3:
            raise InvalidActionError(
                "A division requires at least 3 distinct nodes, got "
                f"{len(nodes)} ({nodes})."
            )
        max_children = tracks.max_children
        if max_children is not None and len(nodes) - 1 > max_children:
            raise InvalidActionError(
                f"A division with {len(nodes) - 1} children exceeds the limit of "
                f"{max_children} children."
            )

        # Checked up front: a node outside the solution would otherwise only fail
        # halfway, after conflicting edges have already been deleted.
        for node in nodes:
            if not tracks.graph_solution.has_node(node):
                raise InvalidActionError(f"Node {node} not in solution")

        times = {node: tracks.get_time(node) for node in nodes}
        earliest_time = min(times.values())
        parents = [node for node, time in times.items() if time == earliest_time]
        if len(parents) != 1:
            raise InvalidActionError(
                "A division requires exactly one node to be earlier in time than the "
                f"others, but nodes {parents} all share the earliest time "
                f"{earliest_time}."
            )

        self.parent = parents[0]
        self.children = [node for node in nodes if node != self.parent]

        # A division exists already if the parent is connected to all children
        self.breaking = all(
            tracks.graph_solution.has_edge(self.parent, child) for child in self.children
        )
        if self.breaking:
            self._break_division()
        else:
            self._make_division()

        if _top_level:
            self.tracks.action_history.add_new_action(self)
            self.tracks.refresh.emit()

    def _break_division(self) -> None:
        """Delete all parent -> child edges."""

        for child in self.children:
            self.actions.append(
                UserDeleteEdge(self.tracks, (self.parent, child), _top_level=False)
            )

    def _make_division(self) -> None:
        """Delete conflicting edges, then add the missing parent -> child edges."""

        # The parent ends up with exactly the given children: remove the others
        for successor in self.tracks.successors(self.parent):
            if successor not in self.children:
                self._delete_conflicting_edge((self.parent, successor))

        for child in self.children:
            if self.tracks.graph_solution.has_edge(self.parent, child):
                continue
            # Other parents of the child stay as a merge if the limit allows it
            predecessors = self.tracks.predecessors(child)
            max_parents = self.tracks.max_parents
            if max_parents is not None and len(predecessors) + 1 > max_parents:
                for predecessor in predecessors:
                    self._delete_conflicting_edge((predecessor, child))
            self.actions.append(
                UserAddEdge(
                    self.tracks, (self.parent, child), merge=True, _top_level=False
                )
            )

    def _delete_conflicting_edge(self, edge: tuple[int, int]) -> None:
        """Delete an edge that prevents the division from being made."""

        warnings.warn(
            f"Removing conflicting edge {edge} to make the division.",
            stacklevel=3,
        )
        self.actions.append(UserDeleteEdge(self.tracks, edge, _top_level=False))
