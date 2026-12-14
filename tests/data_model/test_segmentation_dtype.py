"""Tests for the dtype the segmentation is rendered in."""

import numpy as np
import tracksdata as td

from funtracks.actions import AddNode
from funtracks.data_model import Tracks
from funtracks.user_actions import UserAddNode

from ..conftest import make_2d_square_mask

TOO_BIG = np.iinfo(np.uint32).max + 1


def _add_node(graph: td.graph.BaseGraph, node_id: int, solution: bool = True) -> None:
    """Add a node with a small mask in frame 0 directly to the graph."""
    mask = make_2d_square_mask(start_corner=(90, 90), width=4)
    graph.add_node(
        {
            "t": 0,
            "pos": [92.0, 92.0],
            "area": 16.0,
            "solution": solution,
            td.DEFAULT_ATTR_KEYS.MASK: mask,
            td.DEFAULT_ATTR_KEYS.BBOX: mask.bbox,
        },
        index=node_id,
    )


def _make_tracks(graph: td.graph.BaseGraph) -> Tracks:
    return Tracks(graph, ndim=3, time_attr="t", pos_attr="pos")


def _new_node_attrs(tracks: Tracks) -> dict:
    """Attributes for adding a node with a small mask in frame 0 through AddNode."""
    mask = make_2d_square_mask(start_corner=(90, 90), width=4)
    return {
        "t": 0,
        "track_id": tracks.get_next_track_id(),
        td.DEFAULT_ATTR_KEYS.MASK: mask,
        td.DEFAULT_ATTR_KEYS.BBOX: mask.bbox,
    }


def test_uint32_when_the_ids_fit(get_graph):
    tracks = _make_tracks(get_graph(ndim=3, with_seg=True))

    frame = np.asarray(tracks.segmentation[0])

    assert tracks.segmentation.dtype == np.uint32
    assert frame.dtype == np.uint32
    assert frame[50, 50] == 1


def test_int64_when_an_id_is_too_big(get_graph):
    graph = get_graph(ndim=3, with_seg=True)
    _add_node(graph, TOO_BIG)

    tracks = _make_tracks(graph)

    assert tracks.segmentation.dtype == np.int64
    assert np.asarray(tracks.segmentation[0])[92, 92] == TOO_BIG


def test_a_soft_deleted_id_counts(get_graph):
    """A node outside the solution can be revived, so its id has to fit too."""
    graph = get_graph(ndim=3, with_seg=True)
    _add_node(graph, TOO_BIG, solution=False)

    tracks = _make_tracks(graph)

    assert not tracks.graph_solution.has_node(TOO_BIG)
    assert tracks.segmentation.dtype == np.int64


def test_add_node_widens_for_an_id_that_does_not_fit(get_tracks):
    tracks = get_tracks(ndim=3, with_seg=True, prefill_track_ids=True)
    assert tracks.segmentation.dtype == np.uint32

    AddNode(tracks, TOO_BIG, _new_node_attrs(tracks))

    frame = np.asarray(tracks.segmentation[0])
    assert tracks.segmentation.dtype == np.int64
    assert frame[92, 92] == TOO_BIG
    assert frame[50, 50] == 1  # the nodes that were already there still render


def test_widened_segmentation_on_refresh_undo_and_redo(get_tracks):
    """A viewer takes the new array on refresh, and undo/redo keep rendering."""
    tracks = get_tracks(ndim=3, with_seg=True, prefill_track_ids=True)
    dtypes_on_refresh = []
    tracks.refresh.connect(lambda *_: dtypes_on_refresh.append(tracks.segmentation.dtype))

    UserAddNode(tracks, TOO_BIG, _new_node_attrs(tracks))
    assert dtypes_on_refresh == [np.int64]

    tracks.undo()
    assert np.asarray(tracks.segmentation[0])[92, 92] == 0
    tracks.redo()
    assert np.asarray(tracks.segmentation[0])[92, 92] == TOO_BIG


def test_add_node_keeps_uint32_for_the_largest_uint32_id(get_tracks):
    tracks = get_tracks(ndim=3, with_seg=True, prefill_track_ids=True)
    node_id = TOO_BIG - 1

    AddNode(tracks, node_id, _new_node_attrs(tracks))

    assert tracks.segmentation.dtype == np.uint32
    assert np.asarray(tracks.segmentation[0])[92, 92] == node_id
