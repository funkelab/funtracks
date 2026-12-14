import operator
import tempfile
import uuid
from collections.abc import Sequence
from functools import reduce
from typing import Any
from warnings import warn

import networkx as nx
import numpy as np
import polars as pl
import scipy.ndimage as ndi
import tracksdata as td
from polars.testing import assert_frame_equal
from tracksdata.nodes import Mask


def to_polars_dtype(dtype_or_value: str | Any) -> pl.DataType:
    """Convert a type string or value to polars dtype.

    Args:
        dtype_or_value: Either a type string ("int", "float", "str", "bool")
                       or a value whose type should be inferred

    Returns:
        Corresponding polars dtype

    Raises:
        ValueError: If the type is not supported

    Examples:
        >>> to_polars_dtype("int")
        Int64
        >>> to_polars_dtype(5)
        Int64
        >>> to_polars_dtype(np.int64(5))
        Int64
        >>> to_polars_dtype("")  # String value
        String
    """
    # Check if it's a known type string first
    type_string_mapping = {
        "str": pl.String,
        "int": pl.Int64,
        "float": pl.Float64,
        "bool": pl.Boolean,
        "mask": pl.Object,
        "datetime": pl.Datetime,
        "date": pl.Date,
    }

    if dtype_or_value in type_string_mapping:
        return type_string_mapping[dtype_or_value]

    # If it's a string but not a type name, try as polars type name (backward compat)
    if isinstance(dtype_or_value, str):
        try:
            return getattr(pl, dtype_or_value)
        except AttributeError:
            # It's a string value, not a type name - return String dtype
            return pl.String

    # Otherwise, infer from the value's type
    if isinstance(dtype_or_value, (bool, np.bool_)):
        return pl.Boolean
    elif isinstance(dtype_or_value, (int, np.integer)):
        return pl.Int64
    elif isinstance(dtype_or_value, (float, np.floating)):
        return pl.Float64
    else:
        raise ValueError(f"Unsupported type: {type(dtype_or_value)}")


def _new_empty_backend(
    backend: str = "memory", database: str | None = None
) -> td.graph.BaseGraph:
    """Construct an empty tracksdata base graph on the requested backend.

    Args:
        backend: "memory" for an in-memory ``IndexedRXGraph``, or "sql" for a
            SQLite-backed ``SQLGraph`` at ``database``.
        database: SQLite path (sql backend only). A unique temp file if None.
    """
    if backend == "memory":
        return td.graph.IndexedRXGraph()
    if backend == "sql":
        if database is None:
            database = f"{tempfile.gettempdir()}/funtracks_{uuid.uuid4().hex[:8]}.db"
        return td.graph.SQLGraph(drivername="sqlite", database=database, overwrite=True)
    raise ValueError(f"Unknown backend {backend!r}; expected 'sql' or 'memory'.")


def create_empty_graph(
    node_attributes: list[str] | None = None,
    edge_attributes: list[str] | None = None,
    node_default_values: list[Any] | None = None,
    edge_default_values: list[Any] | None = None,
    database: str | None = None,
    position_attrs: list[str] | None = None,
    ndim: int = 3,
    backend: str = "memory",
) -> td.graph.BaseGraph:
    """
    Create an empty tracksdata base graph with standard node and edge attributes.
    Parameters
    ----------
    node_attributes : list[str] | None
        List of node attribute names to include. (providing time attribute not necessary)
    edge_attributes : list[str] | None
        List of edge attribute names to include.
    node_default_values : list[Any] | None
        List of default values for each node attribute.
        Must match length of node_attributes.
    edge_default_values : list[Any] | None
        List of default values for each edge attribute.
        Must match length of edge_attributes.
    database : str | None
        Path to the SQLite database file. If None, creates a unique temporary file.
        Use ':memory:' for in-memory database (may cause issues with pickling in pytest).
    position_attrs : list[str] | None
        List of position attribute names, e.g. ['pos'] or ['x', 'y', 'z'].
        Defaults to ['pos'] if None.
    ndim : int
        Number of dimensions including time, so 2D+T dataset has ndim = 3.
        Defaults to 3 (2D+time).
    backend : str
        Which tracksdata backend to build: "sql" for a database-backed ``SQLGraph``
        (SQLite at ``database``) or "memory" for an in-memory ``IndexedRXGraph``.
        Defaults to "memory".

    Returns
    -------
    td.graph.BaseGraph
        An empty tracksdata base graph with standard node and edge attributes
        (including a `solution` flag). Tracks builds the solution==True view from it.
    """
    if position_attrs is None:
        position_attrs = ["pos"]

    if node_default_values is not None:
        assert len(node_default_values) == len(node_attributes or []), (
            "Length of node_default_values must match length of node_attributes"
        )
    else:
        node_default_values = [0.0] * len(node_attributes or [])

    if edge_default_values is not None:
        assert len(edge_default_values) == len(edge_attributes or []), (
            "Length of edge_default_values must match length of edge_attributes"
        )
    else:
        edge_default_values = [0.0] * len(edge_attributes or [])

    # Initialize an empty graph on the requested backend.
    graph_td = _new_empty_backend(backend, database)

    # Add standard node and edge attributes
    if "pos" in (node_attributes or []) or any(
        attr in (node_attributes or []) for attr in position_attrs
    ):
        if "pos" in position_attrs:
            graph_td.add_node_attr_key("pos", pl.Array(pl.Float64, ndim - 1))
        else:
            if "x" in position_attrs:
                graph_td.add_node_attr_key("x", default_value=0.0, dtype=pl.Float64)
            if "y" in position_attrs:
                graph_td.add_node_attr_key("y", default_value=0.0, dtype=pl.Float64)
            if "z" in position_attrs:
                graph_td.add_node_attr_key("z", default_value=0.0, dtype=pl.Float64)
    if "mask" in (node_attributes or []):
        graph_td.add_node_attr_key("mask", pl.Object)
    if "bbox" in (node_attributes or []):
        graph_td.add_node_attr_key("bbox", pl.Array(pl.Int64, 2 * (ndim - 1)))
    if "tracklet_id" in (node_attributes or []):
        graph_td.add_node_attr_key("tracklet_id", default_value=-1, dtype=pl.Int64)

    for attr in node_attributes or []:
        # `solution` is handled by the dedicated Boolean/True branch below; never
        # let the generic loop register it (e.g. as Float64/0.0 from a geff import).
        if attr != "solution" and attr not in graph_td.node_attr_keys():
            default_value = node_default_values[(node_attributes or []).index(attr)]
            graph_td.add_node_attr_key(
                attr,
                default_value=default_value
                if not isinstance(default_value, np.ndarray)
                else None,
                dtype=to_polars_dtype(default_value)
                if not isinstance(default_value, np.ndarray)
                else pl.Array(pl.Float64, len(default_value)),  # type: ignore
            )

    for attr in edge_attributes or []:
        # `solution` is handled by the dedicated Boolean/True branch below; never
        # let the generic loop register it (e.g. as Float64/0.0 from a geff import).
        if attr != "solution" and attr not in graph_td.edge_attr_keys():
            default_value = edge_default_values[(edge_attributes or []).index(attr)]
            graph_td.add_edge_attr_key(
                attr,
                default_value=default_value,
                dtype=to_polars_dtype(default_value),
            )
    if "solution" not in graph_td.node_attr_keys():
        graph_td.add_node_attr_key("solution", default_value=True, dtype=pl.Boolean)
    if "solution" not in graph_td.edge_attr_keys():
        graph_td.add_edge_attr_key("solution", default_value=True, dtype=pl.Boolean)

    # Return the full base graph; Tracks builds the solution==True view internally.
    return graph_td


def has_node_id_outside(graph: td.graph.BaseGraph, low: int, high: int) -> bool:
    """Whether the graph has a node id below ``low`` or above ``high``.

    A database counts them without reading every id. In memory listing the ids is
    cheap, and a node id filter selects the wrong nodes on an ``IndexedRXGraph``.
    """
    if isinstance(graph, td.graph.SQLGraph):
        node_id = td.NodeAttr(td.DEFAULT_ATTR_KEYS.NODE_ID)
        return graph.filter((node_id < low) | (node_id > high)).num_nodes() > 0
    node_ids = graph.node_ids()
    return bool(node_ids) and (min(node_ids) < low or max(node_ids) > high)


def create_empty_graphview_graph(*args: Any, **kwargs: Any) -> td.graph.GraphView:
    """Deprecated alias for :func:`create_empty_graph`.

    Returns a solution==True ``GraphView`` of a fresh empty base graph, matching the
    pre-persistent-graph contract (callers expected a view). Funtracks itself uses
    :func:`create_empty_graph` (the base graph) directly; this shim exists for
    downstream code that still expects a view (e.g. motile_tracker, whose solver
    returns ``result.filter().subgraph()`` and falls back to this for empty windows).
    Passing the returned view to :class:`Tracks` still works: the deprecated
    GraphView path unwraps it to its root base graph.

    .. deprecated::
        Use :func:`create_empty_graph` instead.
    """
    warn(
        "create_empty_graphview_graph is deprecated, use create_empty_graph instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    graph = create_empty_graph(*args, **kwargs)
    return graph.filter(
        td.NodeAttr("solution") == True,  # noqa: E712
        td.EdgeAttr("solution") == True,  # noqa: E712
    ).subgraph()


def assert_node_attrs_equal_with_masks(
    object1, object2, check_column_order: bool = False, check_row_order: bool = False
):
    """
    Fully compare the content of two graphs (node attributes and Masks)
    """

    if isinstance(object1, td.graph.BaseGraph) and (
        isinstance(object2, td.graph.BaseGraph)
    ):
        node_attrs1 = object1.node_attrs()
        node_attrs2 = object2.node_attrs()
    elif isinstance(object1, pl.DataFrame) and isinstance(object2, pl.DataFrame):
        node_attrs1 = object1
        node_attrs2 = object2
    else:
        raise ValueError(
            "Both objects must be either tracksdata graphs or polars DataFrames"
        )

    # Check all fields, except masks
    assert_frame_equal(
        node_attrs1.drop("mask"),
        node_attrs2.drop("mask"),
        check_column_order=check_column_order,
        check_row_order=check_row_order,
        check_dtypes=False,
    )
    # Check masks separately
    for node in node_attrs1["node_id"]:
        mask1 = node_attrs1.filter(pl.col("node_id") == node)["mask"].item()
        mask2 = node_attrs2.filter(pl.col("node_id") == node)["mask"].item()
        assert np.array_equal(mask1.bbox, mask2.bbox)
        assert np.array_equal(mask1.mask, mask2.mask)


def pixels_to_td_mask(
    pix: tuple[np.ndarray, ...],
    ndim: int,
    scale: list[float] | None = None,
    include_area: bool = False,
) -> Mask | tuple[Mask, float]:
    """
    Convert pixel coordinates to tracksdata mask format.

    Args:
        pix: Pixel coordinates for 1 node!
        ndim: Number of dimensions (2D or 3D).
        scale: Scale factors for each dimension, used for area calculation
        include_area: Whether to compute and return the area.

    Returns:
        Mask | tuple[Mask, float]: A tuple containing the
            tracksdata mask and the area if include_area is True.
            Otherwise, just the tracksdata mask.
    """

    if include_area and scale is None:
        raise ValueError("Scale must be provided when include_area is True.")

    spatial_dims = ndim - 1  # Handle both 2D and 3D

    # Calculate position and bounding box more efficiently
    bbox = np.zeros(2 * spatial_dims, dtype=int)

    # Calculate bbox and shape in one pass
    for dim in range(spatial_dims):
        pix_dim = dim + 1
        min_val = np.min(pix[pix_dim])
        max_val = np.max(pix[pix_dim])
        bbox[dim] = min_val
        bbox[dim + spatial_dims] = max_val + 1

    # Calculate mask shape from bbox
    mask_shape = bbox[spatial_dims:] - bbox[:spatial_dims]

    # Convert coordinates to mask-local coordinates
    local_coords = [pix[dim + 1] - bbox[dim] for dim in range(spatial_dims)]
    mask_array = np.zeros(mask_shape, dtype=bool)
    mask_array[tuple(local_coords)] = True
    mask = Mask(mask_array, bbox=bbox)

    if include_area:
        area = np.sum(mask_array)
        if scale is not None:
            area *= np.prod(scale[1:])
        return mask, area
    else:
        return mask


def tighten_td_mask(mask: Mask) -> Mask:
    """
    Shrink a mask's bounding box to just enclose its set pixels.

    Callers that build a mask inside a box they already had can leave the box as is and
    tighten once at the end, rather than paying for a crop at every intermediate step.

    Args:
        mask: The mask to tighten. Must have at least one set pixel.

    Returns:
        Mask: The same pixels, with a bounding box that has no empty margin.
            Returned as is if the box is already tight.
    """

    array = mask.mask
    axes = range(array.ndim)

    # Check first if we can return early because the box is tight already, by verifying
    # if every one of its faces holds a set pixel
    if array.size and all(
        array.take(face, axis=axis).any() for axis in axes for face in (0, -1)
    ):
        return mask

    # Reducing onto one axis at a time is cheaper than listing every set pixel
    # when the mask is large.
    extents = [
        np.flatnonzero(array.any(axis=tuple(other for other in axes if other != axis)))
        for axis in axes
    ]
    if any(len(extent) == 0 for extent in extents):
        raise ValueError("Cannot tighten the bounding box of an empty mask.")

    start = np.array([extent[0] for extent in extents])
    stop = np.array([extent[-1] + 1 for extent in extents])

    bbox = np.asarray(mask.bbox)
    offset = bbox[: array.ndim]
    cropped = array[tuple(slice(a, b) for a, b in zip(start, stop, strict=True))]
    return Mask(cropped.copy(), bbox=np.concatenate([start + offset, stop + offset]))


def union_td_masks(masks: Sequence[Mask]) -> Mask:
    """
    Combine masks into one mask covering every pixel any of them sets.

    Args:
        masks: The masks to combine. Must be non-empty, and all masks must have
            the same number of spatial dimensions (they are assumed to belong to
            the same time point).

    Returns:
        Mask: A mask that is True wherever any of the given masks is True, with a
            bounding box tightened around those pixels. Always a freshly allocated
            mask, never one of the inputs, so the caller keeps sole ownership of
            what it passed in and the result can be stored on the graph.
    """

    if len(masks) == 0:
        raise ValueError("Cannot take the union of zero masks.")

    # Tighten the parts first, over their own (small) boxes. The box enclosing
    # tight boxes is itself tight, so the combined mask needs no second pass -
    # which matters because that pass would run over the whole combined box, and
    # combining many small masks spread far apart makes it a big, mostly empty one.
    masks = [tighten_td_mask(mask) for mask in masks]
    if len(masks) == 1:
        # tighten_td_mask hands back an already tight mask unchanged, so copy here:
        # the result is stored on the graph, and the input belongs to the caller.
        return Mask(masks[0].mask.copy(), bbox=masks[0].bbox.copy())

    return reduce(operator.or_, masks)


def td_mask_to_pixels(mask: Mask, time: int, ndim: int) -> tuple[np.ndarray, ...]:
    """
    Convert tracksdata mask to pixel coordinates.

    This is the inverse of pixels_to_td_mask.

    Args:
        mask: Tracksdata Mask object with .mask (boolean array) and .bbox attributes
        time: Time point for this mask
        ndim: Number of dimensions (3 for 2D+time, 4 for 3D+time)

    Returns:
        Tuple of numpy arrays: (time_array, *spatial_coords)
        For 2D: (t, y, x) where each is a 1D array of pixel coordinates
        For 3D: (t, z, y, x) where each is a 1D array of pixel coordinates

    Example:
        >>> mask = Mask(np.array([[True, False], [False, True]]),
        ...             bbox=np.array([10, 20, 12, 22]))
        >>> pixels = td_mask_to_pixels(mask, time=5, ndim=3)
        >>> # Returns: (array([5, 5]), array([10, 11]), array([20, 21]))
    """
    spatial_dims = ndim - 1

    # Find all True pixels in the local mask
    local_coords = np.nonzero(mask.mask)

    # Convert local coordinates to global coordinates by adding bbox offset
    global_coords = []
    for dim in range(spatial_dims):
        global_coords.append(local_coords[dim] + mask.bbox[dim])

    # Create time array with same length as spatial coordinates
    num_pixels = len(local_coords[0])
    time_array = np.full(num_pixels, time, dtype=int)

    # Return as tuple: (time, spatial_dim_0, spatial_dim_1, ...)
    return (time_array, *global_coords)


def segmentation_to_masks(
    segmentation: np.ndarray,
) -> list[tuple[int, int, Mask]]:
    """Convert a segmentation array to individual masks and bounding boxes.

    Parameters
    ----------
    segmentation : np.ndarray
        Segmentation array of shape (T, Z, Y, X) or (T, Y, X)
        Each unique value represents a different segment/object.

    Returns
    -------
    list[tuple[int, int, Mask]]
        List of tuples, one per segment, containing:
        - label (int): original label ID
        - time (int): time point
        - mask (Mask): tracksdata Mask object with boolean mask and bbox
    """
    results = []

    # Process each time point
    for t in range(segmentation.shape[0]):
        time_slice = segmentation[t]

        # Get unique labels
        labels = np.unique(time_slice)
        labels = labels[labels != 0]

        # Find objects for each label
        for label in labels:
            # Create binary mask for this label
            binary_mask = time_slice == label

            # Find bounding box using scipy (same as Ultrack uses)
            slices = ndi.find_objects(binary_mask.astype(int))[0]

            if slices is None:
                continue

            # Extract the cropped mask and ensure C-contiguous for blosc2 serialization
            cropped_mask = np.ascontiguousarray(binary_mask[slices])

            # Convert slices to bbox format (min_*, max_*)
            ndim = len(slices)
            bbox = np.array(
                [slices[i].start for i in range(ndim)]  # min coordinates
                + [slices[i].stop for i in range(ndim)]  # max coordinates
            )

            # Create Mask object
            mask = Mask(cropped_mask, bbox=bbox)

            results.append((int(label), t, mask))

    return results


def add_masks_and_bboxes_to_graph(
    graph: td.graph.BaseGraph,
    segmentation: np.ndarray,
) -> td.graph.BaseGraph:
    """Add mask and bbox attributes to graph nodes from segmentation.

    Parameters
    ----------
    graph : td.graph.BaseGraph
        Graph to add attributes to
    segmentation : np.ndarray
        Segmentation array of shape (T, Z, Y, X) or (T, Y, X)

    Returns
    -------
    td.graph.BaseGraph
        Graph with 'mask' and 'bbox' attributes added to nodes
    """

    # Convert segmentation to masks and bounding boxes
    list_of_masks = segmentation_to_masks(segmentation)

    # Add 'mask' and 'bbox' attributes to graph nodes
    graph.add_node_attr_key("mask", pl.Object)
    graph.add_node_attr_key("bbox", pl.Array(pl.Int64, 2 * (segmentation.ndim - 1)))

    for label, _, mask in list_of_masks:
        if graph.has_node(label):
            graph.nodes[label]["mask"] = mask
            graph.nodes[label]["bbox"] = mask.bbox

    graph.metadata["shape"] = segmentation.shape
    # DEPRECATED: dual-write for motile_tracker, remove later
    graph.metadata["segmentation_shape"] = segmentation.shape

    return graph


def td_relabel_nodes(
    graph, mapping: dict[int, int], backend: str | None = None
) -> td.graph.BaseGraph:
    """Relabel nodes in a tracksdata graph according to a mapping.

    Args:
        graph: A tracksdata graph
        mapping: Dictionary mapping old node IDs to new node IDs
        backend: Backend for the new graph ("memory" or "sql"). If None, matches the
            input graph's backend so relabeling never silently changes it.

    Returns:
        A new tracksdata graph with relabeled nodes
    """

    old_graph = graph
    if backend is None:
        backend = "sql" if isinstance(graph, td.graph.SQLGraph) else "memory"
    new_graph = _new_empty_backend(backend)

    # Copy attribute key registrations with defaults and dtypes
    node_schemas = graph._node_attr_schemas()
    for key, schema in node_schemas.items():
        if key not in ["node_id", "t"]:  # Skip system columns
            new_graph.add_node_attr_key(
                key, default_value=schema.default_value, dtype=schema.dtype
            )

    edge_schemas = graph._edge_attr_schemas()
    for key, schema in edge_schemas.items():
        if key not in ["edge_id", "source_id", "target_id"]:  # Skip system columns
            new_graph.add_edge_attr_key(
                key, default_value=schema.default_value, dtype=schema.dtype
            )

    # Get all data
    old_nodes = old_graph.node_attrs()
    old_edges = old_graph.edge_attrs()

    # Use the provided mapping
    id_mapping = mapping

    # Add nodes with new IDs
    for row in old_nodes.iter_rows(named=True):
        old_id = row.pop("node_id")
        new_id = id_mapping[old_id]
        new_graph.add_node(row, index=new_id)

    # Add edges with remapped IDs
    for row in old_edges.iter_rows(named=True):
        source_id = id_mapping[row["source_id"]]
        target_id = id_mapping[row["target_id"]]
        attrs = {
            k: v for k, v in row.items() if k not in ["edge_id", "source_id", "target_id"]
        }
        new_graph.add_edge(source_id, target_id, attrs)

    # Return the full base graph; Tracks builds the solution==True view internally.
    return new_graph


def convert_graph_nx_to_td(
    graph_nx: nx.DiGraph, backend: str = "memory"
) -> td.graph.BaseGraph:
    """Convert a NetworkX DiGraph to a tracksdata graph.

    Args:
        graph_nx: The NetworkX DiGraph to convert.
        backend: Backend for the new graph ("memory" or "sql").

    Returns:
        A tracksdata graph representing the same graph.
    """

    # Initialize an empty tracksdata graph on the requested backend
    graph_td = _new_empty_backend(backend)

    # Get all nodes and edges with attributes
    all_nodes = list(graph_nx.nodes(data=True))
    all_edges = list(graph_nx.edges(data=True))

    # Add node attribute keys to tracksdata graph
    for attr, value in all_nodes[0][1].items():
        if attr not in graph_td.node_attr_keys():
            default_value: Any  # mypy necessities
            dtype: pl.DataType
            if isinstance(value, list):
                # Array type - always use Float64 for numeric arrays from NetworkX
                # since NetworkX doesn't enforce type consistency across nodes
                default_value = None
                dtype = pl.Array(pl.Float64, len(value))
            else:
                # Scalar type - preserve int vs float distinction from NetworkX
                if isinstance(value, (int, np.integer)):
                    default_value = 0
                    dtype = pl.Int64
                elif isinstance(value, (float, np.floating)):
                    default_value = 0.0
                    dtype = pl.Float64
                else:
                    default_value = ""
                    dtype = pl.String
            graph_td.add_node_attr_key(attr, default_value=default_value, dtype=dtype)
        else:
            if attr != "t":
                raise Warning(
                    f"Node attribute '{attr}' already exists in "
                    f"tracksdata graph. Skipping addition."
                )
    graph_td.add_node_attr_key("solution", default_value=True, dtype=pl.Boolean)

    # Add edge attribute keys to tracksdata graph
    for attr, value in all_edges[0][2].items():
        if attr not in graph_td.edge_attr_keys():
            if isinstance(value, list):
                # Array type - always use Float64 for numeric arrays from NetworkX
                default_value = None
                dtype = pl.Array(pl.Float64, len(value))
            else:
                # Scalar type - always use Float64 for numeric types from NetworkX
                if isinstance(value, (int, float, np.integer, np.floating)):
                    default_value = 0.0
                    dtype = pl.Float64
                else:
                    default_value = ""
                    dtype = pl.String
            graph_td.add_edge_attr_key(attr, default_value=default_value, dtype=dtype)
        else:
            raise Warning(
                f"Edge attribute '{attr}' already exists in tracksdata graph. "
                f"Skipping addition."
            )
    graph_td.add_edge_attr_key("solution", default_value=True, dtype=pl.Boolean)

    # Add node attributes
    for node_id, attrs in all_nodes:
        attrs_copy = dict(attrs)
        # Convert lists to numpy arrays
        for key, value in attrs_copy.items():
            if isinstance(value, list):
                attrs_copy[key] = np.array(value, dtype=np.float64)
        attrs_copy["solution"] = True
        graph_td.add_node(attrs_copy, index=node_id)

    # Add edges
    for source_id, target_id, attrs in all_edges:
        attrs_copy = dict(attrs)
        # Convert lists to numpy arrays
        for key, value in attrs_copy.items():
            if isinstance(value, list):
                attrs_copy[key] = np.array(value, dtype=np.float64)
        attrs_copy["solution"] = True
        graph_td.add_edge(source_id, target_id, attrs_copy)

    # Return the full base graph; Tracks builds the solution==True view internally.
    return graph_td
