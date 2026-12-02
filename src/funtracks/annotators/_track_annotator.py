from __future__ import annotations

import warnings
from collections import defaultdict
from typing import TYPE_CHECKING

import rustworkx as rx
import tracksdata as td

from funtracks.actions import AddNode, DeleteNode, UpdateLineageIDs, UpdateTrackIDs
from funtracks.features import LineageID, TrackletID

from ._graph_annotator import GraphAnnotator

if TYPE_CHECKING:
    from collections.abc import Iterable

    from funtracks.actions import BasicAction
    from funtracks.data_model import Tracks
    from funtracks.features import Feature


DEFAULT_TRACKLET_KEY = "tracklet_id"
DEFAULT_LINEAGE_KEY = "lineage_id"


class TrackAnnotator(GraphAnnotator):
    """A graph annotator that computes tracklet and lineage IDs on the solution view.

    Registered on every Tracks — track ids are a core feature, not a separate "type"
    of tracks. It reads/iterates `graph_solution`; on an empty solution view it simply
    computes nothing until nodes are added. Updating the ids after construction is left
    to Actions.

    Attributes:
        tracklet_id_to_nodes (dict[int, list[int]]): A mapping from tracklet ids to
            nodes in that tracklet
        lineage_id_to_nodes (dict[int, list[int]]): A mapping from lineage ids to nodes
            in that lineage
        max_tracklet_id (int): the maximum tracklet id used in the tracks
        max_lineage_id (int): the maximum lineage id used in the tracks

    Args:
        tracks (Tracks): The tracks to annotate.
        tracklet_key (str | None, optional): The node attribute holding tracklet ids.
            If the graph already holds valid ids under this key they are reused;
            otherwise they are computed. Defaults to DEFAULT_TRACKLET_KEY.
        lineage_key (str | None, optional): The node attribute holding lineage ids.
            Same semantics as tracklet_key. Defaults to DEFAULT_LINEAGE_KEY.
    """

    @property
    def graph(self):
        """Track ids (`tracklet_id`, `lineage_id`) are derived from the solution
        topology, so this annotator reads/iterates the solution view, not the full
        graph (overriding the base default of `graph_full`)."""
        return self.tracks.graph_solution

    @classmethod
    def get_available_features(cls, ndim: int = 3) -> dict[str, Feature]:
        """Get all features that can be computed by this annotator.

        Returns features with default keys. Custom keys can be specified at
        initialization time.

        Args:
            ndim: Total number of dimensions including time (unused for this annotator,
                kept for API consistency). Defaults to 3.

        Returns:
            Dictionary mapping feature keys to Feature definitions.
        """
        return {
            DEFAULT_TRACKLET_KEY: TrackletID(),
            DEFAULT_LINEAGE_KEY: LineageID(),
        }

    def __init__(
        self,
        tracks: Tracks,
        tracklet_key: str | None = DEFAULT_TRACKLET_KEY,
        lineage_key: str | None = DEFAULT_LINEAGE_KEY,
    ):
        self.tracks: Tracks  # Narrow type from base class
        self.tracklet_key = (
            tracklet_key if tracklet_key is not None else DEFAULT_TRACKLET_KEY
        )
        self.lineage_key = lineage_key if lineage_key is not None else DEFAULT_LINEAGE_KEY

        feats = {
            self.tracklet_key: TrackletID(),
            self.lineage_key: LineageID(),
        }
        super().__init__(tracks, feats)

        self.tracklet_id_to_nodes: dict[int, list[int]] = {}
        self.lineage_id_to_nodes: dict[int, list[int]] = {}
        self.max_tracklet_id = 0
        self.max_lineage_id = 0

        # Initialize tracklet bookkeeping if track IDs already exist in the graph
        if tracks.graph_solution.num_nodes() > 0:
            max_id, id_to_nodes = self._get_max_id_and_map(self.tracklet_key)
            self.max_tracklet_id = max_id
            self.tracklet_id_to_nodes = id_to_nodes

        # Initialize lineage bookkeeping if lineage IDs already exist
        if lineage_key is not None and tracks.graph_solution.num_nodes() > 0:
            max_id, id_to_nodes = self._get_max_id_and_map(self.lineage_key)
            self.max_lineage_id = max_id
            self.lineage_id_to_nodes = id_to_nodes

    def _get_max_id_and_map(self, key: str) -> tuple[int, dict[int, list[int]]]:
        """Get the maximum ID value and a mapping from ids to nodes with that id.

        Args:
            key (str): The key holding the id attribute. Can be for tracklets or lineages.

        Returns:
            tuple[int, dict[int, list[int]]]: The maximum id value, and a mapping from
                ids to a list of nodes with that id.
        """
        if key not in self.graph.node_attr_keys():
            return 0, {}
        df = self.graph.node_attrs(attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, key])
        id_to_nodes = defaultdict(list)
        for node, _id in zip(df[td.DEFAULT_ATTR_KEYS.NODE_ID], df[key], strict=True):
            if _id is None:
                continue
            id_to_nodes[_id].append(node)
        max_id = max(id_to_nodes.keys(), default=0)
        return max_id, dict(id_to_nodes)

    def compute(self, feature_keys: list[str] | None = None) -> None:
        """Compute the currently included features and add them to the tracks.

        Args:
            feature_keys: Optional list of specific feature keys to compute.
                If None, computes all currently active features. Keys not in
                self.features (not enabled) are ignored.
        """
        keys_to_compute = self._filter_feature_keys(feature_keys)
        if not keys_to_compute:
            return

        # TODO: move this code to litt-utils
        if self.tracklet_key in keys_to_compute:
            self._assign_tracklet_ids()
        if self.lineage_key in keys_to_compute:
            self._assign_lineage_ids()

    def _assign_ids(
        self, components: Iterable[Iterable[int]], key: str
    ) -> tuple[int, dict[int, list[int]]]:
        """Assign a unique id to each component in the list and return the max used.

        IDs start at 1 and are sequential from there.

        Args:
            components (Iterable[Iterable[int]]): A list of sets of nodes to be labeled
                uniquely. Can be tracklets or lineages.
            key (str): the key to save the unique id at on the graph nodes

        Returns:
            tuple[int, dict[int, list[int]]]: the maximum id used, and a mapping from ids
                to lists of nodes with that id
        """
        id_to_node = {}
        all_nodes = []
        all_ids = []
        _id = 1
        for component in components:
            nodes = list(component)
            all_nodes.extend(nodes)
            all_ids.extend([_id] * len(nodes))
            id_to_node[_id] = nodes
            _id += 1
        if all_nodes:
            self.tracks._set_nodes_attr(all_nodes, key, all_ids)
        return _id - 1, id_to_node

    def _assign_lineage_ids(self) -> None:
        """Add a lineage id attribute to each node of the solution tracks.

        Each connected component will get a unique id, and the relevant class
        attributes will be updated.
        """

        lineages_internal = rx.weakly_connected_components(self.graph.rx_graph)
        # Map each component's internal node indices to external ids in one batched
        # call. node_ids() rebuilds the full external-id list on every call, so calling
        # it per node (as before) was O(N^2).
        lineages_external = [
            self.graph._map_to_external(list(lin)) for lin in lineages_internal
        ]

        max_id, ids_to_nodes = self._assign_ids(lineages_external, self.lineage_key)
        self.max_lineage_id = max_id
        self.lineage_id_to_nodes = ids_to_nodes

    def _assign_tracklet_ids(self) -> None:
        """Add a tracklet id attribute to each node of the solution tracks.

        After removing the tracklet boundary edges (out of a division, into a merge),
        each connected component will get a unique ID,
        and the relevant class attributes will be updated.
        """
        # Work on a plain copy of the underlying rustworkx graph and strip the
        # intertrack (division) edges there. Removing edges through the GraphView is
        # slow because each remove_edge syncs the view's bidirectional edge maps,
        # whereas rustworkx edge removal is in-memory. copy() preserves node indices,
        # so components map back through the original graph's id mapping.
        rx_copy = self.graph.rx_graph.copy()
        # Tracklet boundaries: edges out of a division and edges into a merge. Collect
        # them all before removing any, since removing changes the degrees.
        boundary = {
            (source, target)
            for source, target in rx_copy.edge_list()
            if rx_copy.out_degree(source) >= 2 or rx_copy.in_degree(target) >= 2
        }
        for source, target in boundary:
            rx_copy.remove_edge(source, target)

        track_id = 1
        all_node_ids = []
        all_track_ids = []
        id_to_nodes = {}
        for tracklet in rx.weakly_connected_components(rx_copy):
            # Batched internal -> external mapping (see _assign_lineage_ids).
            node_ids_external = self.graph._map_to_external(list(tracklet))
            all_node_ids.extend(node_ids_external)
            all_track_ids.extend([track_id] * len(node_ids_external))
            id_to_nodes[track_id] = node_ids_external
            track_id += 1
        if all_node_ids:
            self.graph.update_node_attrs(
                attrs={self.tracks.features.tracklet_key: all_track_ids},
                node_ids=all_node_ids,
            )
        # Replace the bookkeeping wholesale (like _assign_lineage_ids) so stale
        # entries — e.g. a phantom tracklet -1 seeded at init from a graph whose
        # tracklet column still held the -1 sentinel — don't survive a recompute.
        self.tracklet_id_to_nodes = id_to_nodes
        self.max_tracklet_id = track_id - 1

    def update(self, action: BasicAction) -> None:
        """Update track-level features based on the action.

        Handles incremental updates for UpdateTrackIDs, UpdateLineageIDs, AddNode, and
        DeleteNode actions.
        Other actions are ignored.

        Args:
            action (BasicAction): The action that triggered this update.
        """

        # Only update if the tracklet feature is enabled
        if self.tracklet_key not in self.features:
            return

        if isinstance(action, UpdateTrackIDs):
            self._handle_update_track_ids(action)
        elif isinstance(action, UpdateLineageIDs):
            self._handle_update_lineage_ids(action)
        elif isinstance(action, AddNode):
            self._handle_add_node(action)
        elif isinstance(action, DeleteNode):
            self._handle_delete_node(action)

    def _handle_update_track_ids(self, action: UpdateTrackIDs) -> None:
        """Handle UpdateTrackIDs action to update tracklet and/or lineage IDs.

        Traverses downstream from start_node, updating:
        - Tracklet IDs: for the linear segment (until a division, a merge, or a
          change in tracklet_id)
        - Lineage IDs: for all downstream nodes (continues through divisions)

        Args:
            action (UpdateTrackIDs): The UpdateTrackIDs action.
        """
        start_node = action.start_node
        old_tracklet_id = action.old_tracklet_id
        new_tracklet_id = action.new_tracklet_id
        new_lineage_id = action.new_lineage_id
        old_lineage_id = action.old_lineage_id
        update_tracklet = (
            new_tracklet_id is not None and self.tracklet_key in self.features
        )
        update_lineage = new_lineage_id is not None and self.lineage_key in self.features

        # Tracklet: the linear chain from start_node, ending at a tracklet boundary
        # (a division or a merge) or where the stored id stops matching.
        tracklet_nodes = []
        if update_tracklet:
            node = start_node
            while self.tracks.get_track_id(node) == old_tracklet_id:
                tracklet_nodes.append(node)
                succs = self.graph.successors(node)
                if len(succs) != 1 or self.graph.in_degree(succs[0]) != 1:
                    break
                node = succs[0]

        # Lineage: every node downstream of start_node
        lineage_nodes = []
        if update_lineage:
            visited = {start_node}
            curr_nodes = [start_node]
            while curr_nodes:
                lineage_nodes.extend(curr_nodes)
                next_nodes = []
                for node in curr_nodes:
                    for succ in self.graph.successors(node):
                        if succ not in visited:
                            visited.add(succ)
                            next_nodes.append(succ)
                curr_nodes = next_nodes

        # Bulk-write all collected node attribute changes in one call each
        if update_tracklet and tracklet_nodes:
            self.graph.update_node_attrs(
                attrs={self.tracklet_key: [new_tracklet_id] * len(tracklet_nodes)},
                node_ids=tracklet_nodes,
            )
        if update_lineage and lineage_nodes:
            self.graph.update_node_attrs(
                attrs={self.lineage_key: [new_lineage_id] * len(lineage_nodes)},
                node_ids=lineage_nodes,
            )

        # Update bookkeeping
        if update_tracklet:
            self._update_tracklet_bookkeeping(
                tracklet_nodes, old_tracklet_id, new_tracklet_id
            )
        if update_lineage:
            assert new_lineage_id is not None  # Ensured by update_lineage check
            self._update_lineage_bookkeeping(
                lineage_nodes, old_lineage_id, new_lineage_id
            )

    def _handle_update_lineage_ids(self, action: UpdateLineageIDs) -> None:
        """Write the given lineage ids and move the nodes in the bookkeeping."""
        if self.lineage_key not in self.features or not action.nodes:
            return
        self.graph.update_node_attrs(
            attrs={self.lineage_key: action.new_lineage_ids}, node_ids=action.nodes
        )
        moves: dict[tuple[int | None, int], list[int]] = defaultdict(list)
        for node, old_id, new_id in zip(
            action.nodes, action.old_lineage_ids, action.new_lineage_ids, strict=True
        ):
            if old_id != new_id:
                moves[(old_id, new_id)].append(node)
        for (old_id, new_id), nodes in moves.items():
            self._update_lineage_bookkeeping(nodes, old_id, new_id)

    def _add_to_tracklet_bookkeeping(self, nodes: list[int], tracklet_id: int) -> None:
        """Add nodes to tracklet bookkeeping.

        Args:
            nodes (list[int]): The nodes to add.
            tracklet_id (int): The tracklet ID to add the nodes to.
        """
        if tracklet_id not in self.tracklet_id_to_nodes:
            self.tracklet_id_to_nodes[tracklet_id] = []
        self.tracklet_id_to_nodes[tracklet_id].extend(nodes)
        if tracklet_id > self.max_tracklet_id:
            self.max_tracklet_id = tracklet_id

    def _remove_from_tracklet_bookkeeping(
        self, nodes: list[int], tracklet_id: int
    ) -> None:
        """Remove nodes from tracklet bookkeeping.

        Args:
            nodes (list[int]): The nodes to remove.
            tracklet_id (int): The tracklet ID to remove the nodes from.
        """
        if tracklet_id not in self.tracklet_id_to_nodes:  # pragma: no cover
            warnings.warn(
                f"Tracklet ID {tracklet_id} not found in bookkeeping. "
                "This may indicate a bug in the annotator.",
                stacklevel=2,
            )
            return
        to_remove = set(nodes)
        remaining = [
            n for n in self.tracklet_id_to_nodes[tracklet_id] if n not in to_remove
        ]
        self.tracklet_id_to_nodes[tracklet_id] = remaining
        if not remaining:
            del self.tracklet_id_to_nodes[tracklet_id]

    def _add_to_lineage_bookkeeping(self, nodes: list[int], lineage_id: int) -> None:
        """Add nodes to lineage bookkeeping.

        Args:
            nodes (list[int]): The nodes to add.
            lineage_id (int): The lineage ID to add the nodes to.
        """
        if lineage_id not in self.lineage_id_to_nodes:
            self.lineage_id_to_nodes[lineage_id] = []
        current = self.lineage_id_to_nodes[lineage_id]
        present = set(current)
        for node in nodes:
            if node not in present:
                present.add(node)
                current.append(node)
        if lineage_id > self.max_lineage_id:
            self.max_lineage_id = lineage_id

    def _remove_from_lineage_bookkeeping(self, nodes: list[int], lineage_id: int) -> None:
        """Remove nodes from lineage bookkeeping.

        Args:
            nodes (list[int]): The nodes to remove.
            lineage_id (int): The lineage ID to remove the nodes from.
        """
        if lineage_id not in self.lineage_id_to_nodes:  # pragma: no cover
            warnings.warn(
                f"Lineage ID {lineage_id} not found in bookkeeping. "
                "This may indicate a bug in the annotator.",
                stacklevel=2,
            )
            return
        to_remove = set(nodes)
        remaining = [
            n for n in self.lineage_id_to_nodes[lineage_id] if n not in to_remove
        ]
        self.lineage_id_to_nodes[lineage_id] = remaining
        if not remaining:
            del self.lineage_id_to_nodes[lineage_id]

    def _update_tracklet_bookkeeping(
        self, nodes: list[int], old_id: int, new_id: int
    ) -> None:
        """Move nodes from old tracklet to new tracklet in bookkeeping.

        Args:
            nodes (list[int]): The nodes to move.
            old_id (int): The old tracklet ID.
            new_id (int): The new tracklet ID.
        """
        self._remove_from_tracklet_bookkeeping(nodes, old_id)
        self._add_to_tracklet_bookkeeping(nodes, new_id)

    def _update_lineage_bookkeeping(
        self, nodes: list[int], old_id: int | None, new_id: int
    ) -> None:
        """Move nodes from old lineage to new lineage in bookkeeping.

        Args:
            nodes (list[int]): The nodes to move.
            old_id (int | None): The old lineage ID, or None if the nodes had no lineage.
            new_id (int): The new lineage ID.
        """
        if old_id is not None:
            self._remove_from_lineage_bookkeeping(nodes, old_id)
        self._add_to_lineage_bookkeeping(nodes, new_id)

    def _handle_add_node(self, action: AddNode) -> None:
        """Handle AddNode action to update bookkeeping.

        Args:
            action (AddNode): The AddNode action.
        """
        node = action.node
        track_id = self.tracks.get_track_id(node)
        self._add_to_tracklet_bookkeeping([node], track_id)

        if self.lineage_key in self.features:
            lineage_id = self.tracks.get_node_attr(node, self.lineage_key)
            if lineage_id is not None:
                self._add_to_lineage_bookkeeping([node], lineage_id)

    def _handle_delete_node(self, action: DeleteNode) -> None:
        """Handle DeleteNode action to update bookkeeping.

        Args:
            action (DeleteNode): The DeleteNode action.
        """
        node = action.node
        track_id = action.attributes.get(self.tracklet_key)
        if track_id is not None:
            self._remove_from_tracklet_bookkeeping([node], track_id)

        if self.lineage_key in self.features:
            lineage_id = action.attributes.get(self.lineage_key)
            if lineage_id is not None:
                self._remove_from_lineage_bookkeeping([node], lineage_id)

    def change_key(self, old_key: str, new_key: str) -> None:
        """Rename a feature key in this annotator.

        Overrides base implementation to also update the tracklet_key and
        lineage_key instance variables.

        Args:
            old_key: Existing key to rename.
            new_key: New key to replace it with.

        Raises:
            KeyError: If old_key does not exist.
        """
        # Call base implementation to update all_features
        super().change_key(old_key, new_key)

        # Update tracklet_key if it matches
        if self.tracklet_key == old_key:
            self.tracklet_key = new_key

        # Update lineage_key if it matches
        if self.lineage_key == old_key:
            self.lineage_key = new_key
