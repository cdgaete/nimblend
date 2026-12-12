"""Long tables: the labels and values of an array, and their digest."""

import hashlib
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from nimblend.sparse import SparseArray

_ENCODING = 1
"""The number that identifies the byte encoding of a digest."""

_NAMES = re.compile(r"[\w.-]+")
"""The characters a table name and a field name contain."""

_KINDS = "iufbUMm"
"""The dtype kinds a long table accepts."""

_NAN = np.uint64(0x7FF8000000000000).view(np.float64)
"""The bit pattern every NaN is written as."""


def to_long(
    array: SparseArray,
) -> tuple[dict[str, npt.NDArray[Any]], npt.NDArray[np.float64]]:
    """Return one label column per dimension and the value of each entry.

    The columns are in entry order, and `from_long` reads them back into an
    equal array. A column of a `StoredCoord` is a label array. A column of a
    `ProductCoord` or a `SubsetCoord` is a 2-D index matrix with one column
    per label. Raises TypeError for an object that is not a `SparseArray`.
    """
    if not isinstance(array, SparseArray):
        raise TypeError(
            f"object of type {type(array).__name__} is not a SparseArray; "
            "pass a SparseArray"
        )
    positions = array.coordinates()
    labels = {
        dim: array.coords[dim].to_index(positions[axis])
        for axis, dim in enumerate(array.dims)
    }
    return labels, array.values()


def _check_name(name: str, kind: str) -> None:
    """Raise ValueError for a name outside the allowed characters."""
    if _NAMES.fullmatch(name) is not None:
        return
    other = next((char for char in name if _NAMES.fullmatch(char) is None), "")
    raise ValueError(
        f"{kind} name {name!r} contains {other!r}; pass a name of letters, "
        f"digits, '_', '-' and '.'"
    )


def _check_tables(
    tables: Mapping[str, Mapping[str, npt.ArrayLike]],
) -> dict[str, dict[str, npt.NDArray[Any]]]:
    """Return `tables` as arrays after checking each name, length and dtype.

    Every field is one-dimensional and has one entry per entry of its
    table. Raises TypeError for a field of another dtype. Raises ValueError
    for a name outside the characters a name contains, for a field that is
    not one-dimensional, for fields of different lengths and for an unsigned
    field with a value above the int64 range.
    """
    checked: dict[str, dict[str, npt.NDArray[Any]]] = {}
    for table, fields in tables.items():
        _check_name(table, "table")
        arrays: dict[str, npt.NDArray[Any]] = {}
        count: int | None = None
        for name, values in fields.items():
            _check_name(name, "field")
            field = np.asarray(values)
            where = f"field {name!r} of table {table!r}"
            if field.ndim != 1:
                raise ValueError(
                    f"{where} has {field.ndim} dimension(s); pass a "
                    "one-dimensional field"
                )
            if field.dtype.kind not in _KINDS:
                raise TypeError(
                    f"{where} has dtype {field.dtype}; pass a field of "
                    "integer, float, bool, unicode, datetime64 or timedelta64"
                )
            if field.dtype.kind == "u" and field.size:
                top = int(np.iinfo(np.int64).max)
                if int(field.max()) > top:
                    raise ValueError(
                        f"{where} is unsigned with a value above the int64 "
                        f"maximum {top}; pass a value of at most {top}"
                    )
            if count is None:
                count = field.size
            elif field.size != count:
                raise ValueError(
                    f"{where} has {field.size} entries and the first field of "
                    f"the table has {count}; pass fields of equal length"
                )
            arrays[name] = field
        checked[table] = arrays
    return checked


def _count(value: int) -> bytes:
    """Return an unsigned 64-bit little-endian encoding of a count."""
    return int(value).to_bytes(8, "little")


def _text(value: str) -> bytes:
    """Return a string as its UTF-8 byte count and its UTF-8 bytes."""
    data = value.encode("utf-8")
    return _count(len(data)) + data


def _field_bytes(field: npt.NDArray[Any]) -> tuple[str, bytes]:
    """Return the type tag and the encoded values of a checked field."""
    kind = field.dtype.kind
    if kind == "b":
        return "bool", np.ascontiguousarray(field, dtype=np.bool_).tobytes()
    if kind in "iu":
        return "int", np.ascontiguousarray(field, dtype="<i8").tobytes()
    if kind == "f":
        values = np.array(field, dtype="<f8")
        values[values == 0.0] = 0.0
        values[np.isnan(values)] = _NAN
        return "float", values.tobytes()
    if kind == "U":
        return "str", b"".join(_text(value) for value in field.tolist())
    unit = np.datetime_data(field.dtype)[0]
    tag = f"{'datetime64' if kind == 'M' else 'timedelta64'}[{unit}]"
    return tag, np.ascontiguousarray(field.astype(np.int64), dtype="<i8").tobytes()


def digest(tables: Mapping[str, Mapping[str, npt.ArrayLike]]) -> str:
    """Return the SHA-256 hex digest of a mapping of long tables.

    Every table is encoded in ascending name order, with its name, its field
    count and its entry count, then each field in field order with its name,
    its type tag and its values. The digest does not depend on the itemsize
    of a unicode field, on the width of an integer field or on the file the
    tables are read from. Raises TypeError for a field of another dtype.
    Raises ValueError for a name outside the characters a name contains, for
    a field that is not one-dimensional, for fields of different lengths and
    for an unsigned field with a value above the int64 range.
    """
    checked = _check_tables(tables)
    parts = [_count(_ENCODING)]
    for table in sorted(checked):
        fields = checked[table]
        parts.append(_text(table))
        parts.append(_count(len(fields)))
        parts.append(_count(next(iter(fields.values())).size if fields else 0))
        for name, field in fields.items():
            tag, data = _field_bytes(field)
            parts.append(_text(name))
            parts.append(_text(tag))
            parts.append(data)
    return hashlib.sha256(b"".join(parts)).hexdigest()
