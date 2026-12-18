import numpy as np
import polars as pl
import pytest
import sqlalchemy as sa

from funtracks.actions import UpdateNodesAttrs
from funtracks.exceptions import InvalidActionError
from funtracks.user_actions import UserUpdateNodesAttrs


@pytest.mark.parametrize("ndim", [3, 4])
@pytest.mark.parametrize("with_seg", [True, False])
class TestUserUpdateNodesAttrs:
    def test_user_update_nodes_attrs(self, get_tracks, ndim, with_seg):
        """Test basic bulk node attribute update functionality."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)

        tracks.graph_solution.add_node_attr_key(
            "label", default_value=None, dtype=pl.Object
        )
        tracks.graph_solution.add_node_attr_key(
            "confidence", default_value=0, dtype=pl.Float64
        )

        attrs = {"label": ["my_label", "my_label"], "confidence": [0.95, 0.95]}
        UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs=attrs)

        for node in [1, 2]:
            assert tracks.get_node_attr(node, "label") == "my_label"
            assert tracks.get_node_attr(node, "confidence") == 0.95

    def test_single_history_entry(self, get_tracks, ndim, with_seg):
        """Updating multiple nodes creates only one history entry."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        tracks.graph_solution.add_node_attr_key(
            "label", default_value=None, dtype=pl.Object
        )

        action = UserUpdateNodesAttrs(
            tracks, nodes=[1, 2, 3], attrs={"label": ["x", "x", "x"]}
        )

        assert len(tracks.action_history.undo_stack) == 1
        assert tracks.action_history.undo_stack[-1] is action

    def test_single_basic_action(self, get_tracks, ndim, with_seg):
        """Updating multiple nodes is one basic action, not one per node."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        tracks.graph_solution.add_node_attr_key(
            "score", default_value=0, dtype=pl.Float64
        )

        action = UserUpdateNodesAttrs(
            tracks, nodes=[1, 2, 3], attrs={"score": [0.1, 0.2, 0.3]}
        )

        assert [type(basic) for basic in action.actions] == [UpdateNodesAttrs]

    def test_undo_redo(self, get_tracks, ndim, with_seg):
        """Undo restores all nodes' attrs to defaults; redo re-applies them."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        tracks.graph_solution.add_node_attr_key(
            "score", default_value=0, dtype=pl.Float64
        )

        action = UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={"score": [0.9, 0.9]})

        for node in [1, 2]:
            assert tracks.get_node_attr(node, "score") == 0.9

        inverse = action.inverse()

        for node in [1, 2]:
            assert tracks.get_node_attr(node, "score") == 0

        inverse.inverse()

        for node in [1, 2]:
            assert tracks.get_node_attr(node, "score") == 0.9

    def test_undo_restores_per_node_values(self, get_tracks, ndim, with_seg):
        """Undo restores each node's own previous value; redo re-applies."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        tracks.graph_solution.add_node_attr_key(
            "score", default_value=0, dtype=pl.Float64
        )
        UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={"score": [0.1, 0.9]})
        UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={"score": [0.5, 0.5]})

        tracks.undo()
        assert tracks.get_nodes_attr([1, 2], "score") == [0.1, 0.9]

        tracks.redo()
        assert tracks.get_nodes_attr([1, 2], "score") == [0.5, 0.5]

    def test_per_node_attrs(self, get_tracks, ndim, with_seg):
        """Test bulk update with different values per node."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        tracks.graph_solution.add_node_attr_key(
            "score", default_value=0, dtype=pl.Float64
        )

        UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={"score": [0.1, 0.9]})

        assert tracks.get_node_attr(1, "score") == 0.1
        assert tracks.get_node_attr(2, "score") == 0.9

    def test_array_attr(self, get_tracks, ndim, with_seg):
        """Test bulk update with array-valued attributes."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        spatial_dims = ndim - 1

        tracks.graph_solution.add_node_attr_key(
            "custom_pos", default_value=None, dtype=pl.Array(pl.Float64, spatial_dims)
        )

        positions = [[float(i)] * spatial_dims for i in range(2)]
        UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={"custom_pos": positions})

        assert np.all(np.asarray(tracks.get_node_attr(1, "custom_pos")) == positions[0])
        assert np.all(np.asarray(tracks.get_node_attr(2, "custom_pos")) == positions[1])

    def test_numpy_array_attr(self, get_tracks, ndim, with_seg):
        """Array values can be numpy arrays (e.g. moved points); undo restores them."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        spatial_dims = ndim - 1

        tracks.graph_solution.add_node_attr_key(
            "custom_pos", default_value=None, dtype=pl.Array(pl.Float64, spatial_dims)
        )
        old = [[1.0] * spatial_dims, [2.0] * spatial_dims]
        new = [np.full(spatial_dims, 3.0), np.full(spatial_dims, 4.0)]
        UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={"custom_pos": old})
        UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={"custom_pos": new})

        assert tracks.get_nodes_attr([1, 2], "custom_pos") == [v.tolist() for v in new]

        tracks.undo()
        assert tracks.get_nodes_attr([1, 2], "custom_pos") == old

    def test_values_not_list_raises(self, get_tracks, ndim, with_seg):
        """Non-list values raise ValueError."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)

        with pytest.raises(ValueError, match="must be a list"):
            UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={"score": 0.9})

    def test_values_length_mismatch_raises(self, get_tracks, ndim, with_seg):
        """List length not matching nodes length raises ValueError."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)

        with pytest.raises(ValueError, match="length"):
            UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={"score": [0.1]})

    def test_protected_attr_raises(self, get_tracks, ndim, with_seg):
        """Passing a protected attribute raises ValueError."""
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        time_key = tracks.features.time_key

        with pytest.raises(ValueError, match="Cannot update attribute"):
            UserUpdateNodesAttrs(tracks, nodes=[1, 2], attrs={time_key: [0, 1]})

    def test_missing_node_changes_nothing(self, get_tracks, tracks_state, ndim, with_seg):
        tracks = get_tracks(ndim=ndim, with_seg=with_seg, prefill_track_ids=True)
        tracks.graph_solution.add_node_attr_key(
            "confidence", default_value=0, dtype=pl.Float64
        )
        before = tracks_state(tracks)
        with pytest.raises(InvalidActionError, match="Node 99 not in the tracks"):
            UserUpdateNodesAttrs(tracks, nodes=[1, 99], attrs={"confidence": [0.5, 0.5]})
        assert tracks_state(tracks) == before


def test_sql_statements_do_not_grow_with_nodes(get_tracks, backend):
    """A batch costs the same number of SQL statements whatever its size."""
    if backend != "sql":
        pytest.skip("Counts SQL statements")
    tracks = get_tracks(ndim=3, with_seg=True, prefill_track_ids=True)
    tracks.graph_solution.add_node_attr_key("score", default_value=0, dtype=pl.Float64)
    statements = []

    def record(conn, cursor, statement, *args):
        statements.append(statement)

    def count(nodes: list[int]) -> int:
        statements.clear()
        UserUpdateNodesAttrs(tracks, nodes=nodes, attrs={"score": [0.5] * len(nodes)})
        return len(statements)

    sa.event.listen(sa.engine.Engine, "before_cursor_execute", record)
    try:
        count([1])  # the first update also reads the graph metadata, once
        one_node = count([1])
        four_nodes = count([1, 2, 3, 4])
    finally:
        sa.event.remove(sa.engine.Engine, "before_cursor_execute", record)

    assert one_node > 0
    assert four_nodes == one_node
