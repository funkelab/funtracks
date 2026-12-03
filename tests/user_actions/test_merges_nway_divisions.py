"""Merges (several parents) and N-way divisions (more than two children).

Fixture graph: nodes 1 (t=0), 2 (t=1), 3 (t=1), 4 (t=2), 5 (t=4), 6 (t=4)
Edges: 1 -> 2, 1 -> 3, 3 -> 4, 4 -> 5
"""

from collections import defaultdict

import pytest
import tracksdata as td

from funtracks.actions import AddEdge, UpdateTrackIDs
from funtracks.data_model import Tracks
from funtracks.exceptions import InvalidActionError
from funtracks.import_export import export_to_csv, import_from_geff, write_to_geff
from funtracks.user_actions import (
    UserAddEdge,
    UserAddNode,
    UserConnectNodes,
    UserDeleteEdge,
    UserDeleteNode,
    UserSetDivision,
    UserSwapPredecessors,
)


def _edges(tracks) -> list[tuple[int, int]]:
    df = tracks.graph_solution.edge_attrs(attr_keys=[])
    return list(
        zip(
            df[td.DEFAULT_ATTR_KEYS.EDGE_SOURCE].to_list(),
            df[td.DEFAULT_ATTR_KEYS.EDGE_TARGET].to_list(),
            strict=True,
        )
    )


def _components(nodes, edges) -> set[frozenset[int]]:
    parent = {node: node for node in nodes}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for source, target in edges:
        parent[find(source)] = find(target)
    groups = defaultdict(set)
    for node in nodes:
        groups[find(node)].add(node)
    return {frozenset(group) for group in groups.values()}


def _partition(ids: dict[int, int]) -> set[frozenset[int]]:
    groups = defaultdict(set)
    for node, _id in ids.items():
        groups[_id].add(node)
    return {frozenset(group) for group in groups.values()}


def ids(tracks) -> dict[int, tuple[int, int]]:
    """The stored (tracklet id, lineage id) of every solution node."""
    return {
        int(node): (tracks.get_track_id(int(node)), tracks.get_lineage_id(int(node)))
        for node in tracks.nodes()
    }


def assert_ids_consistent(tracks) -> None:
    """Stored ids and bookkeeping match the ids derived from the topology."""
    nodes = [int(node) for node in tracks.nodes()]
    edges = _edges(tracks)
    out_degree: defaultdict[int, int] = defaultdict(int)
    in_degree: defaultdict[int, int] = defaultdict(int)
    for source, target in edges:
        out_degree[source] += 1
        in_degree[target] += 1
    inner = [(s, t) for s, t in edges if out_degree[s] < 2 and in_degree[t] < 2]

    stored = ids(tracks)
    tracklets = {node: ids_[0] for node, ids_ in stored.items()}
    lineages = {node: ids_[1] for node, ids_ in stored.items()}
    assert _partition(tracklets) == _components(nodes, inner)
    assert _partition(lineages) == _components(nodes, edges)

    annotator = tracks.track_annotator
    expected_tracklet_map = defaultdict(set)
    expected_lineage_map = defaultdict(set)
    for node in nodes:
        expected_tracklet_map[tracklets[node]].add(node)
        expected_lineage_map[lineages[node]].add(node)
    assert {
        k: set(v) for k, v in annotator.tracklet_id_to_nodes.items()
    } == expected_tracklet_map
    assert {
        k: set(v) for k, v in annotator.lineage_id_to_nodes.items()
    } == expected_lineage_map
    assert annotator.max_tracklet_id >= max(tracklets.values())
    assert annotator.max_lineage_id >= max(lineages.values())


def check_undo_redo(tracks, before) -> None:
    """The last action undoes and redoes to exactly the same ids."""
    after = ids(tracks)
    assert_ids_consistent(tracks)
    assert tracks.undo()
    assert ids(tracks) == before
    assert_ids_consistent(tracks)
    assert tracks.redo()
    assert ids(tracks) == after
    assert_ids_consistent(tracks)


@pytest.fixture
def tracks(get_tracks) -> Tracks:
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    tracks.max_parents = None
    tracks.max_children = None
    return tracks


def add_node(tracks, time) -> int:
    """Add a node in a new track and lineage, return its id."""
    node = tracks.get_next_node_id()
    UserAddNode(
        tracks,
        node,
        {"t": time, "track_id": tracks.get_next_track_id(), "pos": [1.0, 2.0]},
    )
    return node


class TestLimits:
    def test_defaults(self, get_tracks):
        tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
        assert tracks.max_parents == 1
        assert tracks.max_children == 2
        assert not tracks.has_merges()

    def test_invalid_limit(self, tracks):
        with pytest.raises(ValueError, match="integer >= 2"):
            tracks.max_children = 1
        with pytest.raises(ValueError, match="integer >= 1"):
            tracks.max_parents = 0

    def test_raised_to_observed_degrees_on_load(self, get_tracks):
        tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
        # basic actions do not check the limits
        AddEdge(tracks, (2, 5))  # 5: in degree 2
        AddEdge(tracks, (1, 6))  # 1: out degree 3
        loaded = Tracks(tracks.graph_full, ndim=3, features=tracks.features)
        assert loaded.max_parents == 2
        assert loaded.max_children == 3
        assert loaded.has_merges()

    def test_unlimited_not_lowered_on_load(self, tracks):
        loaded = Tracks(tracks.graph_full, ndim=3, features=tracks.features)
        assert loaded.max_parents is None
        assert loaded.max_children is None

    def test_exceed_max_children(self, tracks):
        tracks.max_children = 2
        with pytest.raises(InvalidActionError, match="the limit is 2") as err:
            UserAddEdge(tracks, (1, 6))
        assert not err.value.forceable

    def test_exceed_max_parents(self, tracks):
        tracks.max_parents = 1
        with pytest.raises(InvalidActionError, match="limit of 1 parents") as err:
            UserAddEdge(tracks, (2, 5), merge=True)
        assert err.value.forceable
        # forced: the parent is replaced
        with pytest.warns(UserWarning, match="Removing edge"):
            UserAddEdge(tracks, (2, 5), merge=True, force=True)
        assert tracks.predecessors(5) == [2]

    def test_replace_parent_without_merge(self, tracks):
        with pytest.raises(InvalidActionError, match="already has an in edge"):
            UserAddEdge(tracks, (2, 5))


class TestMerge:
    def test_merge_two_lineages(self, tracks):
        new = add_node(tracks, time=3)
        assert tracks.get_lineage_id(new) != tracks.get_lineage_id(5)
        before = ids(tracks)

        UserAddEdge(tracks, (new, 5), merge=True)

        assert sorted(tracks.predecessors(5)) == [4, new]
        assert tracks.has_merges()
        # the merge node starts a new tracklet, its parents keep theirs
        assert tracks.get_track_id(5) not in {before[4][0], before[new][0]}
        assert tracks.get_track_id(4) == before[4][0]
        # the source's lineage id is kept
        assert tracks.get_lineage_id(new) == tracks.get_lineage_id(5)
        assert tracks.get_lineage_id(1) == before[new][1]
        check_undo_redo(tracks, before)

    def test_merge_with_downstream_root(self, tracks):
        """The joined lineage also reaches upstream of the target: every root of it
        must be relabeled, not only the nodes downstream of the target."""
        a = add_node(tracks, time=3)
        b = add_node(tracks, time=5)
        UserAddEdge(tracks, (a, b))
        UserAddEdge(tracks, (5, b), merge=True)  # b now merges 5 and a
        new_root = add_node(tracks, time=1)
        before = ids(tracks)

        UserAddEdge(tracks, (new_root, a))
        assert len({tracks.get_lineage_id(n) for n in (1, 5, a, b, new_root)}) == 1
        check_undo_redo(tracks, before)

    def test_delete_merge_edge_still_connected(self, tracks):
        # 4 merges 3 and 2, which are both children of 1
        UserAddEdge(tracks, (2, 4), merge=True)
        before = ids(tracks)

        UserDeleteEdge(tracks, (2, 4))

        assert tracks.get_lineage_id(2) == tracks.get_lineage_id(4)
        # 4 continues the tracklet of its remaining parent 3
        assert tracks.get_track_id(4) == tracks.get_track_id(3)
        check_undo_redo(tracks, before)

    def test_delete_merge_edge_splits_lineage(self, tracks):
        new = add_node(tracks, time=3)
        UserAddEdge(tracks, (new, 5), merge=True)
        before = ids(tracks)

        UserDeleteEdge(tracks, (new, 5))

        assert tracks.get_lineage_id(new) != tracks.get_lineage_id(5)
        assert tracks.get_track_id(5) == tracks.get_track_id(4)
        check_undo_redo(tracks, before)

    def test_division_and_merge_on_one_edge(self, tracks):
        before = ids(tracks)
        UserAddEdge(tracks, (1, 5), merge=True)  # 1 divides into 3, 5 merges 1 and 4
        assert len(tracks.successors(1)) == 3
        assert len(tracks.predecessors(5)) == 2
        check_undo_redo(tracks, before)

    def test_merge_onto_division_child(self, tracks):
        """The target already starts its own tracklet: no new tracklet id needed."""
        new = add_node(tracks, time=0)
        before = ids(tracks)
        UserAddEdge(tracks, (new, 2), merge=True)
        assert tracks.get_track_id(2) == before[2][0]
        check_undo_redo(tracks, before)

    def test_delete_merge_parent_node(self, tracks):
        new = add_node(tracks, time=3)
        UserAddEdge(tracks, (new, 5), merge=True)
        before = ids(tracks)

        UserDeleteNode(tracks, new)

        assert tracks.get_track_id(5) == tracks.get_track_id(4)
        check_undo_redo(tracks, before)

    def test_delete_merge_node(self, tracks):
        new = add_node(tracks, time=3)
        UserAddEdge(tracks, (new, 5), merge=True)
        before = ids(tracks)

        UserDeleteNode(tracks, 5)

        assert tracks.get_lineage_id(new) != tracks.get_lineage_id(4)
        check_undo_redo(tracks, before)

    def test_swap_predecessors_of_merge_raises(self, tracks):
        UserAddEdge(tracks, (2, 4), merge=True)
        with pytest.raises(InvalidActionError, match="merge node 4"):
            UserSwapPredecessors(tracks, (4, 6))

    def test_add_node_before_merge_conflicts(self, tracks):
        new = add_node(tracks, time=3)
        UserAddEdge(tracks, (new, 5), merge=True)
        attrs = {"t": 3, "track_id": tracks.get_track_id(5), "pos": [0.0, 0.0]}
        node = tracks.get_next_node_id()
        with pytest.raises(
            InvalidActionError, match="downstream division or merge"
        ) as err:
            UserAddNode(tracks, node, dict(attrs))
        assert err.value.forceable

        before = ids(tracks)
        UserAddNode(tracks, node, dict(attrs), force=True)
        assert tracks.predecessors(5) == [node]
        check_undo_redo(tracks, before)

    def test_add_node_after_merge_parent_conflicts(self, tracks):
        new = add_node(tracks, time=3)
        UserAddEdge(tracks, (new, 5), merge=True)
        # new's only child is the merge node 5, outside new's tracklet
        attrs = {"t": 5, "track_id": tracks.get_track_id(new), "pos": [0.0, 0.0]}
        with pytest.raises(InvalidActionError, match="upstream division or merge"):
            UserAddNode(tracks, tracks.get_next_node_id(), attrs)

    def test_connect_nodes_merge_choice(self, tracks):
        assert UserConnectNodes.has_merge_choice(tracks, [2, 4])
        before = ids(tracks)
        UserConnectNodes(tracks, [2, 4], merge=True)
        assert sorted(tracks.predecessors(4)) == [2, 3]
        check_undo_redo(tracks, before)

    def test_connect_nodes_replace(self, tracks):
        with pytest.warns(UserWarning):
            UserConnectNodes(tracks, [2, 4], force=True)
        assert tracks.predecessors(4) == [2]
        assert_ids_consistent(tracks)

    def test_no_merge_choice_with_limit(self, tracks):
        tracks.max_parents = 1
        assert not UserConnectNodes.has_merge_choice(tracks, [2, 4])


class TestNWayDivision:
    def test_three_way_division(self, tracks):
        before = ids(tracks)
        UserAddEdge(tracks, (1, 6))
        assert len(tracks.successors(1)) == 3
        assert tracks.get_lineage_id(6) == tracks.get_lineage_id(1)
        check_undo_redo(tracks, before)

        three_way = ids(tracks)
        UserDeleteEdge(tracks, (1, 6))
        # the other children keep their ids
        assert tracks.get_track_id(2) == three_way[2][0]
        assert tracks.get_track_id(3) == three_way[3][0]
        check_undo_redo(tracks, three_way)

        two_way = ids(tracks)
        UserDeleteEdge(tracks, (1, 2))
        # one child left: it continues the parent's tracklet
        assert tracks.get_track_id(3) == tracks.get_track_id(1)
        check_undo_redo(tracks, two_way)

    def test_delete_child_of_three_way_division(self, tracks):
        UserAddEdge(tracks, (1, 6))
        before = ids(tracks)
        UserDeleteNode(tracks, 2)
        assert len(tracks.successors(1)) == 2
        assert tracks.get_track_id(3) == before[3][0]
        check_undo_redo(tracks, before)

    def test_set_division_four_nodes(self, tracks):
        before = ids(tracks)
        UserSetDivision(tracks, (1, 2, 3, 6))
        assert sorted(tracks.successors(1)) == [2, 3, 6]
        check_undo_redo(tracks, before)

        # toggling again breaks the whole division
        UserSetDivision(tracks, (1, 2, 3, 6))
        assert tracks.successors(1) == []
        assert_ids_consistent(tracks)

    def test_set_division_keeps_other_parents_as_merge(self, tracks):
        # 4 already has parent 3; with unlimited parents it stays as a merge
        UserSetDivision(tracks, (2, 4, 6))
        assert sorted(tracks.predecessors(4)) == [2, 3]
        assert_ids_consistent(tracks)


def test_delete_division_root_splits_lineage(get_tracks):
    """Deleting the root of a division leaves two separate lineages."""
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    before = ids(tracks)
    UserDeleteNode(tracks, 1)
    assert tracks.get_lineage_id(2) != tracks.get_lineage_id(3)
    check_undo_redo(tracks, before)


def test_recompute_matches_incremental(tracks):
    new = add_node(tracks, time=3)
    UserAddEdge(tracks, (new, 5), merge=True)
    UserAddEdge(tracks, (1, 6))
    incremental = ids(tracks)
    tracks.track_annotator.compute()
    recomputed = ids(tracks)
    assert _partition({n: i[0] for n, i in incremental.items()}) == _partition(
        {n: i[0] for n, i in recomputed.items()}
    )
    assert _partition({n: i[1] for n, i in incremental.items()}) == _partition(
        {n: i[1] for n, i in recomputed.items()}
    )


class TestPersistence:
    def test_geff_roundtrip(self, tracks, tmp_path):
        new = add_node(tracks, time=3)
        UserAddEdge(tracks, (new, 5), merge=True)
        tracks.max_children = 4
        write_to_geff(tracks, tmp_path / "tracks.geff")

        loaded = import_from_geff(tmp_path / "tracks.geff")
        assert loaded.max_parents is None
        assert loaded.max_children == 4
        assert sorted(loaded.predecessors(5)) == [4, new]
        assert_ids_consistent(loaded)

    def test_geff_without_limits_raises_them(self, get_tracks, tmp_path):
        tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
        AddEdge(tracks, (2, 5))  # a merge in data that does not record limits
        tracks.graph_full.metadata.pop("funtracks_max_parents", None)
        write_to_geff(tracks, tmp_path / "tracks.geff")

        loaded = import_from_geff(tmp_path / "tracks.geff")
        assert loaded.max_parents == 2

    def test_csv_export_refuses_merges(self, tracks, tmp_path):
        UserAddEdge(tracks, (2, 4), merge=True)
        with pytest.raises(ValueError, match="merges"):
            export_to_csv(tracks, tmp_path / "tracks.csv")

    def test_csv_export_nway_division(self, tracks, tmp_path):
        UserAddEdge(tracks, (1, 6))
        export_to_csv(tracks, tmp_path / "tracks.csv")
        assert (tmp_path / "tracks.csv").exists()


def test_update_track_ids_lineage_arg_deprecated(get_tracks):
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    with pytest.warns(DeprecationWarning, match="UpdateLineageIDs"):
        UpdateTrackIDs(tracks, 6, lineage_id=tracks.get_next_lineage_id())
