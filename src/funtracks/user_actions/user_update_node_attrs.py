from __future__ import annotations

from typing import TYPE_CHECKING
from warnings import warn

from ..actions._base import ActionGroup
from ..actions.update_node_attrs import UpdateNodesAttrs

if TYPE_CHECKING:
    from typing import Any

    from funtracks.data_model import Tracks


class UserUpdateNodeAttrs(ActionGroup):
    """User action for updating node attributes.

    This wraps the basic UpdateNodesAttrs action and adds it to the action history
    for undo/redo functionality. Protected attributes (time, annotator-managed features)
    cannot be updated.

    .. deprecated::
        Use :class:`UserUpdateNodesAttrs` instead, which updates any number of nodes
        in one action.
    """

    def __init__(
        self,
        tracks: Tracks,
        node: int,
        attrs: dict[str, Any],
        _top_level: bool = True,
    ):
        """
        Args:
            tracks (Tracks): The tracks to update the node attributes for
            node (int): The node to update the attributes for
            attrs (dict[str, Any]): A mapping from attribute name to new attribute
                values for the given node.
            _top_level (bool): If True, add this action to the history and emit
                refresh. Set to False when used as a sub-action inside a compound
                action. Defaults to True.

        Raises:
            ValueError: If a protected attribute is in the given attribute mapping.
        """
        warn(
            "UserUpdateNodeAttrs is deprecated, use UserUpdateNodesAttrs instead.",
            DeprecationWarning,
            # One more than usual: ActionGroup wraps __init__ to roll back on failure
            stacklevel=3,
        )
        super().__init__(tracks, actions=[])
        self.tracks: Tracks  # Narrow type from base class

        # Call the basic UpdateNodesAttrs action, for the one node
        self.actions.append(
            UpdateNodesAttrs(
                tracks, [node], {attr: [value] for attr, value in attrs.items()}
            )
        )

        if _top_level:
            self.tracks.action_history.add_new_action(self)
            self.tracks.refresh.emit()
