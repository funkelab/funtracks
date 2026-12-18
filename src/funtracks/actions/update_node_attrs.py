from __future__ import annotations

from typing import TYPE_CHECKING
from warnings import warn

import numpy as np

from ._base import BasicAction
from .serialization import decode_value, derived_keys, encode_value

if TYPE_CHECKING:
    from typing import Any

    from funtracks.data_model import Tracks
    from funtracks.data_model.tracks import Node


class UpdateNodesAttrs(BasicAction):
    """Action for user updates to the attributes of many nodes in one backend call.
    Cannot update protected attributes (time, area, track id), as these are controlled
    by internal application logic."""

    def __init__(
        self,
        tracks: Tracks,
        nodes: list[Node],
        attrs: dict[str, list[Any]],
    ):
        """
        Args:
            tracks (Tracks): The tracks to update the node attributes for
            nodes (list[Node]): The nodes to update the attributes for
            attrs (dict[str, list[Any]]): A mapping from attribute name to the new
                attribute values, one per node, in the same order as nodes.

        Raises:
            ValueError: If a protected attribute is in the given attribute mapping.
        """
        super().__init__(tracks)
        # Cannot modify annotator-managed features or time
        protected_attrs = set(tracks.annotators.all_features.keys())
        protected_attrs.add(tracks.features.time_key)

        for attr in attrs:
            if attr in protected_attrs:
                raise ValueError(f"Cannot update attribute {attr} manually")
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

    def to_dict(self) -> dict[str, Any]:
        """The action as a JSON-ready dict for the history log.

        Track ids are left out, since replay recomputes them.
        """
        left_out = derived_keys(self.tracks)
        attrs = {k: v for k, v in self.new_attrs.items() if k not in left_out}
        return {
            "a": "UpdateNodesAttrs",
            "nodes": self.nodes,
            "attrs": encode_value(attrs),
        }

    @classmethod
    def from_dict(cls, tracks: Tracks, d: dict[str, Any]) -> UpdateNodesAttrs:
        """Apply the action described by a dict from ``to_dict``."""
        # Not cls: the deprecated single-node subclass takes other arguments
        return UpdateNodesAttrs(tracks, d["nodes"], decode_value(d["attrs"]))

    def _apply(self) -> None:
        """Set new attributes"""
        self.tracks._set_nodes_attrs(self.nodes, self.new_attrs)
        self.tracks.notify_annotators(self)


class UpdateNodeAttrs(UpdateNodesAttrs):
    """Action for user updates to the attributes of one node.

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
            attrs (dict[str, Any]): A mapping from attribute name to the new attribute
                value for the given node.

        Raises:
            ValueError: If a protected attribute is in the given attribute mapping.
        """
        warn(
            "UpdateNodeAttrs is deprecated, use UpdateNodesAttrs instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(tracks, [node], {attr: [value] for attr, value in attrs.items()})
