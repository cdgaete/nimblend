"""Long tables: the labels and values of an array, their digest and their files."""

import hashlib
import json
import os
import re
import secrets
import shutil
import zipfile
from collections.abc import Mapping
from pathlib import Path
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

_ARCHIVE = ".npz"
"""The suffix of an archive path; any other path is a directory."""

_NATIVE = frozenset({"s", "ms", "us", "ns"})
"""The time units that Arrow stores as a timestamp or a duration."""

_DTYPE_KEY = b"nimblend.dtype"
"""The key of the parquet field metadata that stores a numpy dtype."""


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


_JSON = (str, int, float, bool, type(None))
"""The types `json.dumps` writes as themselves."""


def _canonical(value: Any) -> Any:
    """Return a value as canonical JSON, with a float zero as 0.0.

    A mapping is returned as a dict, a list or a tuple as a list, a numpy
    scalar as its `.item()` and a float equal to zero as `0.0`. Raises
    TypeError for a mapping key that is not a string and for a value that is
    not one of str, int, float, bool, None, a mapping, a list or a tuple.
    """
    if isinstance(value, Mapping):
        converted: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"document key {key!r} is not a string; pass a key of type str"
                )
            converted[key] = _canonical(item)
        return converted
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value == 0.0:
        return 0.0
    if not isinstance(value, _JSON):
        raise TypeError(
            f"document value of type {type(value).__name__} is not "
            "JSON-compatible; pass a value json.dumps writes"
        )
    return value


def digest(
    tables: Mapping[str, Mapping[str, npt.ArrayLike]],
    document: Mapping[str, Any] | None = None,
) -> str:
    """Return the SHA-256 hex digest of long tables and of a document.

    Every table is encoded in ascending name order, with its name, its field
    count and its entry count, then each field in field order with its name,
    its type tag and its values. The digest does not depend on the itemsize
    of a unicode field, on the width of an integer field or on the file the
    tables are read from. Raises TypeError for a field of another dtype.
    Raises ValueError for a name outside the characters a name contains, for
    a field that is not one-dimensional, for fields of different lengths and
    for an unsigned field with a value above the int64 range.

    `document` is a mapping or None. With a mapping, the digest is computed from
    the canonical JSON of the document and the digest of the tables, in that
    order: keys in ascending order, a tuple as a list, a numpy scalar as its
    Python value and a float zero as `0.0`. Raises TypeError for a `document`
    that is not a mapping, for a key that is not a string and for a value
    `json.dumps` does not write.
    """
    checked = _check_tables(tables)
    tables_digest = _digest_tables(checked)
    if document is None:
        return tables_digest
    if not isinstance(document, Mapping):
        raise TypeError(
            f"document is of type {type(document).__name__}; pass a mapping or None"
        )
    text = json.dumps(
        _canonical(document),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=True,
        ensure_ascii=False,
    )
    return hashlib.sha256((text + tables_digest).encode()).hexdigest()


def _digest_tables(tables: Mapping[str, Mapping[str, npt.NDArray[Any]]]) -> str:
    """Return the SHA-256 hex digest of a mapping of checked tables."""
    parts = [_count(_ENCODING)]
    for table in sorted(tables):
        fields = tables[table]
        parts.append(_text(table))
        parts.append(_count(len(fields)))
        parts.append(_count(next(iter(fields.values())).size if fields else 0))
        for name, field in fields.items():
            tag, data = _field_bytes(field)
            parts.append(_text(name))
            parts.append(_text(tag))
            parts.append(data)
    return hashlib.sha256(b"".join(parts)).hexdigest()


def write_tables(
    path: str | os.PathLike[str],
    tables: Mapping[str, Mapping[str, npt.ArrayLike]],
) -> None:
    """Write a mapping of long tables to an archive or a directory.

    A path that ends in `.npz` is written as one npz archive. Any other path
    is written as a directory with one `<name>.parquet` file per table.
    Raises TypeError for a field of another dtype. Raises ValueError for a
    name outside the characters a name contains, for a field that is not
    one-dimensional, for fields of different lengths and for an unsigned
    field with a value above the int64 range. Raises FileExistsError for a
    directory that has an entry that is not a parquet file. Raises ImportError
    when pyarrow is not installed and the path is a directory.
    """
    checked = _check_tables(tables)
    target = Path(path)
    if target.suffix == _ARCHIVE:
        _write_archive(target, checked)
    else:
        _write_directory(target, checked)


def read_tables(path: str | os.PathLike[str]) -> dict[str, dict[str, npt.NDArray[Any]]]:
    """Return every table of an archive or a directory as named fields.

    A path that ends in `.npz` is read as an npz archive. Any other path is
    read as a directory of parquet files. An integer field is returned as
    int64 and a unicode field as a numpy unicode array. A datetime64 or
    timedelta64 field is returned with the unit it was written with. Raises
    FileNotFoundError for a path that does not exist. Raises ImportError when
    pyarrow is not installed and the path is a directory. Raises ValueError
    for a parquet field whose stored dtype is not datetime64 or timedelta64.
    """
    target = Path(path)
    if target.suffix == _ARCHIVE:
        return _read_archive(target)
    return _read_directory(target)


def _write_archive(
    target: Path, tables: Mapping[str, Mapping[str, npt.NDArray[Any]]]
) -> None:
    """Write one structured array per table into an npz archive."""
    written = _temporary(target)
    try:
        with open(written, "xb") as written_file:
            with zipfile.ZipFile(written_file, "w", zipfile.ZIP_DEFLATED) as archive:
                for name, fields in tables.items():
                    with archive.open(f"{name}.npy", "w") as entry:
                        np.lib.format.write_array(
                            entry, _record(fields), version=(3, 0), allow_pickle=False
                        )
        os.replace(written, target)
    except BaseException:
        written.unlink(missing_ok=True)
        raise


def _read_archive(target: Path) -> dict[str, dict[str, npt.NDArray[Any]]]:
    """Return every table of an npz archive as named fields."""
    tables: dict[str, dict[str, npt.NDArray[Any]]] = {}
    with np.load(target, allow_pickle=False) as archive:
        for name in archive.files:
            record = archive[name]
            tables[name] = {
                field: _numpy_values(record[field], None)
                for field in record.dtype.names or ()
            }
    return tables


def _record(fields: Mapping[str, npt.NDArray[Any]]) -> npt.NDArray[Any]:
    """Return a structured array with one field per field of a table."""
    record = np.empty(
        next(iter(fields.values())).size if fields else 0,
        dtype=np.dtype([(name, field.dtype) for name, field in fields.items()]),
    )
    for name, field in fields.items():
        record[name] = field
    return record


def _write_directory(
    target: Path, tables: Mapping[str, Mapping[str, npt.NDArray[Any]]]
) -> None:
    """Write one parquet file per table into a directory beside the target."""
    pa, parquet = _parquet_modules("writing")
    if target.is_dir():
        foreign = sorted(
            entry.name for entry in target.iterdir() if entry.suffix != ".parquet"
        )
        if foreign:
            raise FileExistsError(
                f"directory {target} has the entries {foreign}; remove them or "
                "pass another path"
            )
    elif target.exists():
        raise FileExistsError(
            f"path {target} is a file; pass a path that ends in .npz or a "
            "directory path"
        )
    staging = _temporary(target)
    staging.mkdir()
    earlier: Path | None = None
    try:
        for name, fields in tables.items():
            _write_parquet(pa, parquet, staging / f"{name}.parquet", fields)
        if target.exists():
            reserved = _temporary(target)
            target.rename(reserved)
            earlier = reserved
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if earlier is not None:
            earlier.rename(target)
        raise
    if earlier is not None:
        shutil.rmtree(earlier, ignore_errors=True)


def _temporary(target: Path) -> Path:
    """Return an unused path beside the target for a temporary file or directory."""
    return target.parent / f".{target.name}-{secrets.token_hex(8)}.tmp"


def _read_directory(target: Path) -> dict[str, dict[str, npt.NDArray[Any]]]:
    """Return every table of a directory of parquet files as named fields."""
    parquet = _parquet_modules("reading")[1]
    if not target.is_dir():
        raise FileNotFoundError(
            f"path {target} is not a directory; pass a path that ends in .npz "
            "or a directory path"
        )
    foreign = sorted(
        entry.name for entry in target.iterdir() if entry.suffix != ".parquet"
    )
    if foreign:
        raise ValueError(
            f"directory {target} has the entries {foreign}; remove them or pass "
            "another path"
        )
    return {
        entry.stem: _read_parquet(parquet, entry) for entry in sorted(target.iterdir())
    }


def _parquet_modules(operation: str) -> tuple[Any, Any]:
    """Return pyarrow and pyarrow.parquet, or raise ImportError.

    `operation` is "writing" or "reading"; the message contains it. Raises
    ImportError when pyarrow is not installed.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as parquet
    except ImportError:
        raise ImportError(
            f"{operation} parquet requires pyarrow; install nimblend[parquet]"
        ) from None
    return pa, parquet


def _write_parquet(
    pa: Any, parquet: Any, target: Path, fields: Mapping[str, npt.NDArray[Any]]
) -> None:
    """Write one checked table as a parquet file."""
    built = {name: _parquet_values(pa, field) for name, field in fields.items()}
    schema = pa.schema(
        [
            pa.field(name, values.type, metadata=metadata)
            for name, (values, metadata) in built.items()
        ]
    )
    table = pa.Table.from_arrays(
        [values for values, _ in built.values()], schema=schema
    )
    parquet.write_table(table, target, compression="zstd")


def _parquet_values(
    pa: Any, field: npt.NDArray[Any]
) -> tuple[Any, dict[bytes, bytes] | None]:
    """Return the Arrow array of a checked field and its field metadata."""
    kind = field.dtype.kind
    if kind in "iu":
        return pa.array(np.ascontiguousarray(field, dtype=np.int64)), None
    if kind == "b":
        return pa.array(np.ascontiguousarray(field, dtype=np.bool_)), None
    if kind == "f":
        return pa.array(np.ascontiguousarray(field, dtype=np.float64)), None
    if kind == "U":
        return pa.array(field.astype(str)), None
    unit = np.datetime_data(field.dtype)[0]
    values = field if unit in _NATIVE else field.astype(np.int64)
    return pa.array(values), {_DTYPE_KEY: str(field.dtype).encode()}


def _read_parquet(parquet: Any, target: Path) -> dict[str, npt.NDArray[Any]]:
    """Return the fields of one parquet file as arrays."""
    table = parquet.read_table(target)
    fields: dict[str, npt.NDArray[Any]] = {}
    for name in table.column_names:
        values = table.column(name).to_numpy(zero_copy_only=False)
        where = f"field {name!r} at {target}"
        fields[name] = _numpy_values(
            values, _stored_dtype(table.schema.field(name).metadata, where)
        )
    return fields


def _stored_dtype(
    metadata: Mapping[bytes, bytes] | None, where: str
) -> np.dtype[Any] | None:
    """Return the dtype a field metadata stores, or None without one.

    Raises ValueError for a stored dtype that is not datetime64 or
    timedelta64, and for a metadata value that is not a dtype.
    """
    given = (metadata or {}).get(_DTYPE_KEY)
    if given is None:
        return None
    try:
        dtype = np.dtype(given.decode())
    except (TypeError, UnicodeDecodeError):
        dtype = None
    if dtype is None or dtype.kind not in "Mm":
        raise ValueError(
            f"{where} has the metadata {given!r}; store a datetime64 or "
            "timedelta64 dtype"
        )
    return dtype


def _numpy_values(
    values: npt.NDArray[Any], dtype: np.dtype[Any] | None
) -> npt.NDArray[Any]:
    """Return a read array as int64, as unicode, or as the dtype it stores."""
    if dtype is not None:
        return values.astype(dtype)
    if values.dtype.kind in "iu":
        return values.astype(np.int64)
    if values.dtype.kind == "O":
        return np.asarray(values, dtype=str)
    return values
