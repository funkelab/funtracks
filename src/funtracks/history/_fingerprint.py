"""Identify the graph state a history log starts from."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from funtracks.data_model import Tracks


def fingerprint(tracks: Tracks) -> dict[str, Any]:
    """Fingerprint of the solution's nodes and edges.

    Track ids are deliberately left out: they are recomputed from the edges and can
    differ between loads of the same graph.

    Args:
        tracks: The tracks to fingerprint.

    Returns:
        dict[str, Any]: ``n_nodes``, ``n_edges``, ``max_node_id`` and ``digest``, a
            SHA-256 over the sorted node ids and edges.
    """
    solution = tracks.graph_solution
    node_ids = np.sort(np.asarray(solution.node_ids(), dtype=np.int64))
    edges = np.asarray(solution.edge_list(), dtype=np.int64).reshape(-1, 2)
    # Sort edges by source, then target
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    sha = hashlib.sha256()
    sha.update(node_ids.tobytes())
    sha.update(np.ascontiguousarray(edges).tobytes())
    return {
        "n_nodes": int(node_ids.size),
        "n_edges": int(edges.shape[0]),
        "max_node_id": int(node_ids[-1]) if node_ids.size else None,
        "digest": "sha256:" + sha.hexdigest(),
    }


def baseline_mismatches(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """The fingerprint fields that differ, as readable messages.

    Args:
        expected: The fingerprint recorded in the log.
        actual: The fingerprint of the tracks being replayed onto.

    Returns:
        list[str]: One message per differing field; empty if they match.
    """
    return [
        f"{field}: log has {expected.get(field)!r}, tracks have {value!r}"
        for field, value in actual.items()
        if expected.get(field) != value
    ]
