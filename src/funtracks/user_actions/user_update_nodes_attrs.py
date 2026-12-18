from __future__ import annotations

from typing import TYPE_CHECKING

from funtracks.exceptions import InvalidActionError

from ..actions._base import ActionGroup
from ..actions.update_node_attrs import UpdateNodesAttrs

if TYPE_CHECKING:
    from typing import Any

    from funtracks.data_model import Tracks


class UserUpdateNodesAttrs(ActionGroup):
    """Update attributes on multiple nodes in a single action.

    Applies one basic UpdateNodesAttrs, so the graph is read and written once for the
    entire batch, and history and refresh are handled once, rather than per-node.

    Args:
        tracks: The tracks to update node attributes for.
        nodes: The node ids to update.
        attrs: A dict mapping attribute names to a list of values, one per node.
            For scalar attributes: ``{"score": [0.1, 0.9]}``.
            For array attributes: ``{"pos": [[1, 2], [3, 4]]}``.
            All lists must have the same length as nodes.
    """

    def __init__(
        self,
        tracks: Tracks,
        nodes: list[int],
        attrs: dict[str, list[Any]],
    ):
        super().__init__(tracks, actions=[])
        self.tracks: Tracks  # Narrow type from base class
        for key, values in attrs.items():
            if not isinstance(values, list):
                raise ValueError(
                    f"Values for attribute '{key}' must be a list, "
                    f"got {type(values).__name__}"
                )
            if len(values) != len(nodes):
                raise ValueError(
                    f"Values list for attribute '{key}' has length {len(values)}, "
                    f"expected {len(nodes)}"
                )
        # Check before applying anything. graph_full, not the solution: soft-deleted
        # candidates may be updated too. One read for all nodes: has_node would be a
        # query per node on a SQL-backed graph.
        try:
            tracks.get_nodes_attr(nodes, tracks.features.time_key)
        except KeyError as error:
            raise InvalidActionError(
                f"Node {error.args[0]} not in the tracks, can't update"
            ) from error
        self.actions.append(UpdateNodesAttrs(tracks, nodes, attrs))

        self.tracks.action_history.add_new_action(self)
        self.tracks.refresh.emit()
