from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from funtracks.exceptions import InvalidActionError

from ..actions._base import ActionGroup
from ._id_updates import add_edge
from .user_delete_edge import UserDeleteEdge

if TYPE_CHECKING:
    from funtracks.data_model import Tracks


class UserAddEdge(ActionGroup):
    """Assumes that the endpoints already exist and have track ids.

    If the target already has a parent, the edge either replaces that parent (with
    ``force``) or, with ``merge=True`` and if ``tracks.max_parents`` allows it, makes
    the target a merge. A source that already has children becomes a division, as long
    as ``tracks.max_children`` allows it.

    Args:
        tracks (Tracks): the tracks to add the edge to
        edge (tuple[int, int]): The edge to add
        force (bool, optional): Whether to force the action by removing the existing
            incoming edges of the target when they conflict. Defaults to False.
        merge (bool, optional): Whether to keep the existing parents of the target and
            make it a merge, if ``tracks.max_parents`` allows it. Defaults to False.
        _top_level (bool): If True, add this action to the history and emit refresh.
            Set to False when used as a sub-action inside a compound action.
            Defaults to True.

    Raises:
        InvalidActionError: If an endpoint is not in the solution, if the source
            would exceed ``tracks.max_children`` (not forceable), or if the target
            has a parent that cannot be kept (forceable).
    """

    def __init__(
        self,
        tracks: Tracks,
        edge: tuple[int, int],
        force: bool = False,
        merge: bool = False,
        _top_level: bool = True,
    ):
        super().__init__(tracks, actions=[])
        self.tracks: Tracks  # Narrow type from base class
        source, target = edge
        if not tracks.graph_solution.has_node(source):
            raise InvalidActionError(
                f"Source node {source} not in solution yet - must be added before edge"
            )
        if not tracks.graph_solution.has_node(target):
            raise InvalidActionError(
                f"Target node {target} not in solution yet - must be added before edge"
            )

        # Existing parents of the target that have to go: all of them, unless they
        # can be kept as a merge.
        parents = self.tracks.predecessors(target)
        max_parents = self.tracks.max_parents
        can_merge = merge and (max_parents is None or len(parents) + 1 <= max_parents)
        replaced = [] if can_merge else [(pred, target) for pred in parents]
        if replaced and not force:
            if merge:
                message = (
                    f"Cannot add a parent to node {target}: it would exceed the limit "
                    f"of {max_parents} parents"
                )
            else:
                message = (
                    "Cannot make a merge edge in a tracking solution: node "
                    f"{target} already has an in edge"
                )
            raise InvalidActionError(message, forceable=True)

        # Check before applying anything. Removing a replaced edge lowers the out
        # degree when that edge starts at the source.
        out_degree_source = len(self.tracks.successors(source))
        out_degree_source -= sum(pred == source for pred, _ in replaced)
        max_children = self.tracks.max_children
        if max_children is not None and out_degree_source + 1 > max_children:
            raise InvalidActionError(
                f"Cannot add edge: node {source} already has {out_degree_source} "
                f"children, the limit is {max_children}"
            )

        if replaced:
            for replaced_edge in replaced:
                warnings.warn(
                    f"Removing edge {replaced_edge} to add new edge without merging.",
                    stacklevel=2,
                )
                self.actions.append(
                    UserDeleteEdge(self.tracks, replaced_edge, _top_level=False)
                )

        add_edge(self.tracks, edge, self.actions)

        if _top_level:
            self.tracks.action_history.add_new_action(self)
            self.tracks.refresh.emit()
