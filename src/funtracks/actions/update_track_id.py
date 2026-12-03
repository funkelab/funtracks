from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

from ._base import BasicAction

if TYPE_CHECKING:
    from funtracks.data_model import Tracks
    from funtracks.data_model.tracks import Node


class UpdateTrackIDs(BasicAction):
    """Update tracklet ID and optionally lineage ID starting from a node.

    This action captures the old IDs before updating, enabling proper undo/redo.
    The actual ID updates are performed by TrackAnnotator via notify_annotators().

    The two updates have different scopes:
    - Tracklet ID: Updated for the linear track segment starting at start_node,
      following successors until a tracklet boundary (a division or a merge) is
      encountered or the track ends.
    - Lineage ID (deprecated): Updated for all nodes downstream of start_node,
      including all branches after divisions. This misses upstream branches of a
      merge; use :class:`UpdateLineageIDs` instead.

    Args:
        tracks: The tracks to update
        start_node: The node ID of the first node to update.
        tracklet_id: The new tracklet id to assign to the track segment.
        lineage_id: Deprecated, use :class:`UpdateLineageIDs`. The new lineage id to
            assign to all nodes downstream of start_node. If None, lineage ID is not
            updated. Defaults to None.
    """

    def __init__(
        self,
        tracks: Tracks,
        start_node: Node,
        tracklet_id: int | None = None,
        lineage_id: int | None = None,
    ):
        super().__init__(tracks)
        self.tracks: Tracks  # Narrow type from base class
        self.start_node = start_node
        if lineage_id is not None:
            warnings.warn(
                "UpdateTrackIDs(lineage_id=...) is deprecated and will be removed in "
                "funtracks v2.0. Use UpdateLineageIDs instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        # Capture old tracklet ID
        self.old_tracklet_id = self.tracks.get_track_id(start_node)
        self.new_tracklet_id = tracklet_id

        # Capture old lineage ID (before any changes)
        self.new_lineage_id = lineage_id
        self.old_lineage_id = self.tracks.get_lineage_id(start_node)

        self._apply()

    def inverse(self) -> BasicAction:
        """Restore the previous tracklet_id and lineage_id."""
        old_lineage_id = self.old_lineage_id if self.new_lineage_id is not None else None
        return UpdateTrackIDs(
            self.tracks,
            self.start_node,
            self.old_tracklet_id,
            old_lineage_id,
        )

    def _apply(self) -> None:
        """Assign new track IDs to the track starting with start_node.

        Delegates to TrackAnnotator via notify_annotators(), which performs the
        actual track ID walking and updates.
        """
        self.tracks.notify_annotators(self)


class UpdateLineageIDs(BasicAction):
    """Set the lineage id of an explicit set of nodes.

    Used when lineages join or split: the affected nodes are a whole (part of a)
    weakly connected component, which with merges can extend upstream of any single
    start node, so they are passed explicitly instead of found by traversal.

    Args:
        tracks: The tracks to update.
        nodes: The nodes to relabel.
        lineage_ids: The new lineage id, either one id for all nodes or one per node.
    """

    def __init__(
        self,
        tracks: Tracks,
        nodes: list[Node],
        lineage_ids: int | list[int],
    ):
        super().__init__(tracks)
        self.tracks: Tracks  # Narrow type from base class
        self.nodes = list(nodes)
        # a single id may also be a float or numpy scalar (e.g. a Float64 column)
        if not isinstance(lineage_ids, list | tuple | np.ndarray):
            lineage_ids = [lineage_ids] * len(self.nodes)
        self.new_lineage_ids = list(lineage_ids)
        self.old_lineage_ids = self.tracks.get_nodes_attr(
            self.nodes, self.tracks.features.lineage_key
        )
        self._apply()

    def inverse(self) -> BasicAction:
        """Restore the previous lineage ids."""
        return UpdateLineageIDs(self.tracks, self.nodes, list(self.old_lineage_ids))

    def _apply(self) -> None:
        """Delegate the write and the bookkeeping to TrackAnnotator."""
        self.tracks.notify_annotators(self)


def __getattr__(name: str):
    """Provide backwards compatibility for UpdateTrackID."""
    if name == "UpdateTrackID":
        import warnings

        warnings.warn(
            "UpdateTrackID is deprecated and will be removed in funtracks v2.0. "
            "Use UpdateTrackIDs instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return UpdateTrackIDs
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
