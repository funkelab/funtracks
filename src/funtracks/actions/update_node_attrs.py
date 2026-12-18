from __future__ import annotations

from typing import TYPE_CHECKING
from warnings import warn

import numpy as np

from ._base import BasicAction

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any

    from funtracks.data_model import Tracks
    from funtracks.data_model.tracks import Node


def _check_not_protected(tracks: Tracks, attrs: Iterable[str]) -> None:
    """Raise a ValueError if any of the attributes is annotator-managed or the time."""
    protected_attrs = set(tracks.annotators.all_features.keys())
    protected_attrs.add(tracks.features.time_key)

    for attr in attrs:
        if attr in protected_attrs:
            raise ValueError(f"Cannot update attribute {attr} manually")


class UpdateNodeAttrs(BasicAction):
    """Action for user updates to node attributes. Cannot update protected
    attributes (time, area, track id), as these are controlled by internal application
    logic.

    .. deprecated::
        Use :class:`UpdateNodesAttrs` instead, which updates any number of nodes in
        one backend call.
    """

    def __init__(
        self,
        tracks: Tracks,
        node: Node,
        attrs: dict[str, Any],
    ):
        """
        Args:
            tracks (Tracks): The tracks to update the node attributes for
            node (Node): The node to update the attributes for
            attrs (dict[str, Any]): A mapping from attribute name to list of new attribute
                values for the given nodes.

        Raises:
            ValueError: If a protected attribute is in the given attribute mapping.
        """
        warn(
            "UpdateNodeAttrs is deprecated, use UpdateNodesAttrs instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(tracks)
        _check_not_protected(tracks, attrs)
        self.node = int(node)
        self.prev_attrs = {attr: self.tracks.get_node_attr(node, attr) for attr in attrs}
        self.new_attrs = attrs
        self._apply()

    def inverse(self) -> BasicAction:
        """Restore previous attributes"""
        return UpdateNodesAttrs(
            self.tracks,
            [self.node],
            {attr: [value] for attr, value in self.prev_attrs.items()},
        )

    def _apply(self) -> None:
        """Set new attributes"""
        for attr, value in self.new_attrs.items():
            self.tracks._set_node_attr(self.node, attr, value)
        self.tracks.notify_annotators(self)


class UpdateNodesAttrs(BasicAction):
    """Action for user updates to the attributes of many nodes in one backend call,
    instead of one read and one write per node. Cannot update protected attributes,
    like UpdateNodeAttrs."""

    def __init__(
        self,
        tracks: Tracks,
        nodes: Iterable[Node],
        attrs: Mapping[str, Sequence[Any]],
    ):
        """
        Args:
            tracks (Tracks): The tracks to update the node attributes for
            nodes (Iterable[Node]): The nodes to update the attributes for
            attrs (Mapping[str, Sequence[Any]]): A mapping from attribute name to the
                new attribute values, one per node, in the same order as nodes.

        Raises:
            ValueError: If a protected attribute is in the given attribute mapping.
        """
        super().__init__(tracks)
        _check_not_protected(tracks, attrs)
        self.nodes = [int(node) for node in nodes]
        self.prev_attrs = {
            attr: self.tracks.get_nodes_attr(self.nodes, attr) for attr in attrs
        }
        # Arrays are stored as lists, as Tracks._set_node_attr does for a single node
        self.new_attrs = {
            attr: [list(v) if isinstance(v, np.ndarray) else v for v in values]
            for attr, values in attrs.items()
        }
        self._apply()

    def inverse(self) -> BasicAction:
        """Restore previous attributes"""
        return UpdateNodesAttrs(self.tracks, self.nodes, self.prev_attrs)

    def _apply(self) -> None:
        """Set new attributes"""
        self.tracks._set_nodes_attrs(self.nodes, self.new_attrs)
        self.tracks.notify_annotators(self)
