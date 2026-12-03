import numpy as np
import pytest

from funtracks.exceptions import InvalidActionError
from funtracks.user_actions import UserAddNode, UserDeleteNode, UserDeleteNodes


@pytest.mark.parametrize("ndim", [3, 4])
@pytest.mark.parametrize("with_seg", [True, False])
class TestUserAddDeleteNode:
    def test_user_add_invalid_node(self, get_tracks, ndim, with_seg):
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        # duplicate node
        with pytest.raises(InvalidActionError, match="Node .* already exists"):
            attrs = {"t": 5, "track_id": 1}
            UserAddNode(tracks, node=1, attributes=attrs)

        # no time
        with pytest.raises(InvalidActionError, match="Cannot add node without time"):
            attrs = {"track_id": 1}
            UserAddNode(tracks, node=7, attributes=attrs)

        # no track_id
        with pytest.raises(InvalidActionError, match="Cannot add node without track id"):
            attrs = {"t": 1}
            UserAddNode(tracks, node=7, attributes=attrs)

        # upstream division
        with pytest.raises(
            InvalidActionError,
            match="Cannot add node here - upstream division or merge detected",
        ):
            attrs = {"t": 2, "track_id": 1}
            UserAddNode(tracks, node=7, attributes=attrs)

    def test_user_delete_invalid_node(self, get_tracks, ndim, with_seg):
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)

        # a node id that never existed
        with pytest.raises(InvalidActionError, match="Node 99 not in solution"):
            UserDeleteNode(tracks, 99)

        # an already soft-deleted node: still present in graph_full, so the guard must
        # check graph_solution. Previously this escaped as a bare KeyError from the
        # view's internal id mapping.
        UserDeleteNode(tracks, 5)
        assert tracks.graph_full.has_node(5)
        assert not tracks.graph_solution.has_node(5)
        with pytest.raises(InvalidActionError, match="Node 5 not in solution"):
            UserDeleteNode(tracks, 5)

        # the failed delete left the tracks usable and undo still restores node 5
        assert tracks.undo()
        assert tracks.graph_solution.has_node(5)

    def test_user_add_node(self, get_tracks, ndim, with_seg):
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        # add a node to replace a skip edge between node 4 in time 2 and node 5 in time 4
        node_id = 7
        track_id = 3
        time = 3
        position = [50, 50, 50] if ndim == 4 else [50, 50]
        attributes = {
            "track_id": track_id,
            "pos": position,
            "t": time,
        }
        if with_seg:
            seg_copy = np.asarray(tracks.segmentation).copy()
            if ndim == 3:
                seg_copy[time, position[0], position[1]] = node_id
            else:
                seg_copy[time, position[0], position[1], position[2]] = node_id
            pixels = np.nonzero(seg_copy == node_id)
            del attributes["pos"]
        else:
            pixels = None
        graph = tracks.graph_solution
        assert not graph.has_node(node_id)
        assert graph.has_edge(4, 5)
        action = UserAddNode(tracks, node_id, attributes, pixels=pixels)
        assert graph.has_node(node_id)
        assert not graph.has_edge(4, 5)
        assert graph.has_edge(4, node_id)
        assert graph.has_edge(node_id, 5)
        assert tracks.get_position(node_id) == position
        assert tracks.get_track_id(node_id) == track_id
        if with_seg:
            assert tracks.get_node_attr(node_id, "area") == 1

        inverse = action.inverse()
        assert not graph.has_node(node_id)
        assert graph.has_edge(4, 5)

        inverse.inverse()
        assert graph.has_node(node_id)
        assert not graph.has_edge(4, 5)
        assert graph.has_edge(4, node_id)
        assert graph.has_edge(node_id, 5)
        assert tracks.get_position(node_id) == position
        assert tracks.get_track_id(node_id) == track_id
        if with_seg:
            assert tracks.get_node_attr(node_id, "area") == 1
        # TODO: error if node already exists?

    def test_user_delete_node(self, get_tracks, ndim, with_seg):
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        # delete node in middle of track. Should skip-connect 3 and 5 with span 3
        node_id = 4

        graph = tracks.graph_solution
        assert graph.has_node(node_id)
        assert graph.has_edge(3, node_id)
        assert graph.has_edge(node_id, 5)
        assert not graph.has_edge(3, 5)

        action = UserDeleteNode(tracks, node_id)
        assert not graph.has_node(node_id)
        assert not graph.has_edge(3, node_id)
        assert not graph.has_edge(node_id, 5)
        assert graph.has_edge(3, 5)

        inverse = action.inverse()
        assert graph.has_node(node_id)
        assert graph.has_edge(3, node_id)
        assert graph.has_edge(node_id, 5)
        assert not graph.has_edge(3, 5)

        inverse.inverse()
        assert not graph.has_node(node_id)
        assert not graph.has_edge(3, node_id)
        assert not graph.has_edge(node_id, 5)
        assert graph.has_edge(3, 5)

        # Regression: calling action.inverse() a second time (undo after redo after undo)
        action.inverse()
        assert graph.has_node(node_id)
        assert graph.has_edge(3, node_id)
        assert graph.has_edge(node_id, 5)
        assert not graph.has_edge(3, 5)
        # TODO: error if node doesn't exist?

    def test_user_delete_node_after_division(self, get_tracks, ndim, with_seg):
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        # delete first node after division. Should relabel the other child
        # to be the same track as parent
        parent_node = 1
        node_id = 2
        sib = 3

        graph = tracks.graph_solution
        assert graph.has_node(node_id)
        assert graph.has_edge(parent_node, node_id)
        parent_track_id = tracks.get_track_id(parent_node)
        node_track_id = tracks.get_track_id(node_id)
        sib_track_id = tracks.get_track_id(sib)
        assert parent_track_id != node_track_id
        assert parent_track_id != sib_track_id
        assert node_track_id != sib_track_id

        action = UserDeleteNode(tracks, node_id)
        assert not graph.has_node(node_id)
        assert graph.has_edge(parent_node, sib)
        assert tracks.get_track_id(sib) == parent_track_id

        inverse = action.inverse()
        assert graph.has_node(node_id)
        assert graph.has_edge(parent_node, node_id)
        assert tracks.get_track_id(parent_node) == parent_track_id
        assert tracks.get_track_id(node_id) == node_track_id
        assert tracks.get_track_id(sib) == sib_track_id

        inverse.inverse()
        assert not graph.has_node(node_id)
        assert graph.has_edge(parent_node, sib)
        assert tracks.get_track_id(sib) == parent_track_id

    def test_user_delete_nodes(self, get_tracks, ndim, with_seg):
        """Test bulk deletion of multiple nodes in a single action."""
        # Graph structure: 1 → 2, 1 → 3 → 4 → 5, and 6 (separate)
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        graph = tracks.graph_solution

        # Save original state
        original_nodes = set(graph.node_ids())
        original_edges = set(graph.edge_ids())
        original_track_ids = {n: tracks.get_track_id(n) for n in original_nodes}

        # Delete nodes 4 and 6 (mid-track node and isolated node)
        nodes_to_delete = [4, 6]
        action = UserDeleteNodes(tracks, nodes_to_delete)

        # Both nodes removed
        assert not graph.has_node(4)
        assert not graph.has_node(6)
        # Track reconnected: 3 → 5 (skip edge replacing 3 → 4 → 5)
        assert graph.has_edge(3, 5)
        assert not graph.has_edge(3, 4)
        assert not graph.has_edge(4, 5)

        # Single history entry
        assert tracks.action_history.undo_stack[-1] is action

        # Undo restores all nodes and edges
        inverse = action.inverse()
        assert set(graph.node_ids()) == original_nodes
        assert set(graph.edge_ids()) == original_edges
        for node in original_nodes:
            assert tracks.get_track_id(node) == original_track_ids[node]

        # Redo re-deletes
        inverse.inverse()
        assert not graph.has_node(4)
        assert not graph.has_node(6)
        assert graph.has_edge(3, 5)

    def test_add_node_without_position_changes_nothing(
        self, get_tracks, tracks_state, ndim, with_seg
    ):
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        # Track 3 has nodes 4 (t=2) and 5 (t=4), so adding to it at t=3 deletes the
        # skip edge (4, 5) first. That must not happen when the node is invalid.
        before = tracks_state(tracks)
        with pytest.raises(ValueError, match="Must provide position or segmentation"):
            UserAddNode(tracks, node=7, attributes={"t": 3, "track_id": 3})
        assert tracks_state(tracks) == before

    def test_delete_nodes_with_invalid_node_changes_nothing(
        self, get_tracks, tracks_state, ndim, with_seg
    ):
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        before = tracks_state(tracks)
        with pytest.raises(InvalidActionError, match="Node 99 not in solution"):
            UserDeleteNodes(tracks, [5, 99])
        assert tracks_state(tracks) == before

    def test_delete_nodes_with_duplicates(self, get_tracks, ndim, with_seg):
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        UserDeleteNodes(tracks, [5, 5])
        assert not tracks.graph_solution.has_node(5)
        assert tracks.undo()
        assert tracks.graph_solution.has_node(5)
