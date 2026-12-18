import pytest

from funtracks.actions import (
    UpdateNodeAttrs,
    UpdateNodesAttrs,
)
from funtracks.features import Feature


@pytest.mark.parametrize("ndim", [3, 4])
def test_update_node_attrs(get_tracks, ndim, recwarn):
    tracks = get_tracks(ndim=ndim, with_seg=True, prefill_track_ids=True)
    node = 1

    new_feature = Feature(
        feature_type="node",
        value_type="float",
        num_values=1,
        display_name="Score",
        default_value=None,
    )
    tracks.add_feature("score", new_feature)

    action = UpdateNodeAttrs(tracks, node, {"score": 1.0})
    assert tracks.get_node_attr(node, "score") == 1.0

    inverse = action.inverse()
    assert tracks.get_node_attr(node, "score") == -1.0

    inverse.inverse()
    assert tracks.get_node_attr(node, "score") == 1.0

    # Deprecated: the call warns, pointing at the caller; undo and redo do not
    deprecations = [
        w for w in recwarn if "UpdateNodeAttrs is deprecated" in str(w.message)
    ]
    assert [w.filename for w in deprecations] == [__file__]


@pytest.mark.parametrize("ndim", [3, 4])
def test_update_nodes_attrs(get_tracks, ndim):
    tracks = get_tracks(ndim=ndim, with_seg=True, prefill_track_ids=True)
    nodes = [1, 2]

    new_feature = Feature(
        feature_type="node",
        value_type="float",
        num_values=1,
        display_name="Score",
        default_value=None,
    )
    tracks.add_feature("score", new_feature)
    # Give the nodes different previous values for the inverse to restore
    UpdateNodesAttrs(tracks, [1], {"score": [0.5]})

    action = UpdateNodesAttrs(tracks, nodes, {"score": [1.0, 2.0]})
    assert tracks.get_nodes_attr(nodes, "score") == [1.0, 2.0]

    inverse = action.inverse()
    assert tracks.get_nodes_attr(nodes, "score") == [0.5, -1.0]

    inverse.inverse()
    assert tracks.get_nodes_attr(nodes, "score") == [1.0, 2.0]


@pytest.mark.filterwarnings("ignore:UpdateNodeAttrs is deprecated")
@pytest.mark.parametrize("attr", ["t", "area", "track_id"])
def test_update_protected_attr(get_tracks, attr):
    tracks = get_tracks(ndim=3, with_seg=True, prefill_track_ids=True)
    with pytest.raises(ValueError, match="Cannot update attribute .* manually"):
        UpdateNodeAttrs(tracks, 1, {attr: 2})
    with pytest.raises(ValueError, match="Cannot update attribute .* manually"):
        UpdateNodesAttrs(tracks, [1, 2], {attr: [2, 2]})
