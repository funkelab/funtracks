"""Encode attribute values as JSON and back, for the history log.

``BasicAction.to_dict`` and ``from_dict`` write and read an action as its class name
and constructor arguments, with the values encoded here:

- JSON scalars stay as they are; numpy scalars become Python scalars.
- numpy arrays become ``{"__a__": [...], "dtype": "float64"}``, so they decode back
  to arrays of the same dtype.
- Masks become ``{"__mask__": {"bbox", "shape", "bits"}}``, with the pixels packed
  to bits and compressed.
- Lists and tuples become JSON lists. Dict keys become strings.
"""

from __future__ import annotations

import base64
import zlib
from typing import Any

import numpy as np
from tracksdata.nodes import Mask


def encode_value(value: Any) -> Any:
    """Encode an attribute value as something ``json.dumps`` can write.

    Args:
        value: The value to encode.

    Returns:
        Any: A JSON-ready value that ``decode_value`` turns back into ``value``.
    """
    if isinstance(value, Mask):
        mask = np.asarray(value.mask, dtype=bool)
        bits = zlib.compress(np.packbits(mask.ravel()).tobytes())
        return {
            "__mask__": {
                "bbox": [int(v) for v in np.asarray(value.bbox).ravel()],
                "shape": list(mask.shape),
                "bits": base64.b64encode(bits).decode("ascii"),
            }
        }
    if isinstance(value, np.ndarray):
        return {"__a__": encode_value(value.tolist()), "dtype": value.dtype.name}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list | tuple):
        return [encode_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): encode_value(v) for k, v in value.items()}
    return value


def decode_value(value: Any) -> Any:
    """Decode a value written by ``encode_value``.

    Args:
        value: The JSON value to decode.

    Returns:
        Any: The decoded value. Tuples come back as lists.
    """
    if isinstance(value, list):
        return [decode_value(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "__mask__" in value:
        d = value["__mask__"]
        shape = tuple(d["shape"])
        bits = np.frombuffer(zlib.decompress(base64.b64decode(d["bits"])), np.uint8)
        mask = np.unpackbits(bits, count=int(np.prod(shape))).astype(bool)
        return Mask(mask.reshape(shape), bbox=np.asarray(d["bbox"], dtype=np.int64))
    if "__a__" in value:
        return np.asarray(value["__a__"], dtype=value["dtype"])
    return {k: decode_value(v) for k, v in value.items()}
