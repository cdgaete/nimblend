import hashlib
import re

import numpy as np
import pytest

import nimblend as nb

LABELS = [
    np.array(["a", "b", "c"]),
    np.array([10, 20, 30]),
    np.array(
        ["2030-01-01T00", "2030-01-01T01", "2030-01-01T02"], dtype="datetime64[s]"
    ),
    np.array([1, 2, 3], dtype="timedelta64[h]"),
]


@pytest.mark.parametrize("labels", LABELS)
def test_to_long_inverts_from_long(labels):
    coords = {"t": nb.StoredCoord(labels)}
    arr = nb.from_long(("t",), coords, {"t": labels[[2, 0]]}, np.array([5.0, 6.0]))
    got, values = nb.to_long(arr)
    assert got["t"].tolist() == labels[[0, 2]].tolist()
    assert values.tolist() == [6.0, 5.0]
    back = nb.from_long(arr.dims, arr.coords, got, values)
    assert back.dims == arr.dims and back.values().tolist() == [6.0, 5.0]


def test_to_long_raises_for_an_object_that_is_not_a_sparse_array():
    with pytest.raises(TypeError):
        nb.to_long(np.ones(3))


def test_digest_is_64_hex_characters():
    assert re.fullmatch(r"[0-9a-f]{64}", nb.digest({"a": {"x": np.array([1.0])}}))


def test_digest_does_not_depend_on_unicode_itemsize_or_integer_width():
    assert nb.digest({"a": {"x": np.array(["ab"], dtype="<U2")}}) == nb.digest(
        {"a": {"x": np.array(["ab"], dtype="<U9")}}
    )
    assert nb.digest({"a": {"x": np.array([1], dtype=np.int32)}}) == nb.digest(
        {"a": {"x": np.array([1], dtype=np.int64)}}
    )


def test_digest_writes_negative_zero_and_every_nan_as_one_value():
    other_nan = np.frombuffer(np.uint64(0x7FF8000000000001).tobytes(), dtype=np.float64)
    assert nb.digest({"a": {"v": np.array([-0.0])}}) == nb.digest(
        {"a": {"v": np.array([0.0])}}
    )
    assert nb.digest({"a": {"v": other_nan}}) == nb.digest(
        {"a": {"v": np.array([np.nan])}}
    )


def test_digest_does_not_depend_on_the_order_of_the_tables():
    one, two = {"x": np.array([1.0])}, {"x": np.array([2.0])}
    assert nb.digest({"a": one, "b": two}) == nb.digest({"b": two, "a": one})


def test_digest_changes_with_each_part():
    base = {"a": {"k": np.array(["p", "q"]), "value": np.array([1.0, 2.0])}}
    changed = [
        {"a": {"k": np.array(["p", "q"]), "value": np.array([1.0, 3.0])}},
        {"a": {"k": np.array(["p", "r"]), "value": np.array([1.0, 2.0])}},
        {"a": {"j": np.array(["p", "q"]), "value": np.array([1.0, 2.0])}},
        {"b": {"k": np.array(["p", "q"]), "value": np.array([1.0, 2.0])}},
        {"a": {"value": np.array([1.0, 2.0]), "k": np.array(["p", "q"])}},
        {"a": {"k": np.array(["pq", ""]), "value": np.array([1.0, 2.0])}},
        {"a": {"k": np.array(["p", "q"]), "value": np.array([1, 2])}},
    ]
    assert len({nb.digest(base), *(nb.digest(t) for t in changed)}) == 1 + len(changed)


def test_digest_raises_for_an_invalid_table():
    with pytest.raises(TypeError):
        nb.digest({"a": {"x": np.array([object()])}})
    with pytest.raises(ValueError):
        nb.digest({"a": {"x": np.ones(2), "y": np.ones(3)}})
    with pytest.raises(ValueError):
        nb.digest({"a": {"x": np.ones((2, 2))}})
    with pytest.raises(ValueError):
        nb.digest({"a/b": {"x": np.ones(2)}})


def test_digest_raises_for_an_unsigned_value_above_the_int64_range():
    with pytest.raises(ValueError):
        nb.digest({"a": {"x": np.array([2**63], dtype=np.uint64)}})
    top = 2**63 - 1
    assert nb.digest({"a": {"x": np.array([top], dtype=np.uint64)}}) == nb.digest(
        {"a": {"x": np.array([top], dtype=np.int64)}}
    )


def test_digest_accepts_a_name_with_a_non_ascii_letter():
    assert re.fullmatch(r"[0-9a-f]{64}", nb.digest({"η": {"Zürich": np.array([1.0])}}))


def test_digest_with_a_document_combines_the_document_and_the_tables():
    tables = {"a": {"x": np.array([1.0])}}
    document = {"b": [1, 2.5, "c"], "a": {"k": None, "t": True}}
    text = '{"a":{"k":null,"t":true},"b":[1,2.5,"c"]}'
    expected = hashlib.sha256((text + nb.digest(tables)).encode()).hexdigest()
    assert nb.digest(tables, document=document) == expected


def test_digest_without_a_document_is_unchanged():
    tables = {"a": {"x": np.array([1.0])}}
    assert nb.digest(tables) == nb.digest(tables, document=None)


def test_a_document_digest_normalizes_zero_numpy_scalars_and_tuples():
    tables = {"a": {"x": np.array([1.0])}}
    base = nb.digest(tables, document={"v": 0.0, "n": 3, "s": [1, 2]})
    assert (
        nb.digest(tables, document={"v": -0.0, "n": np.int64(3), "s": (1, 2)}) == base
    )
    assert (
        nb.digest(tables, document={"v": np.float64(-0.0), "n": 3, "s": [1, 2]}) == base
    )


def test_a_document_digest_does_not_depend_on_key_order():
    tables = {"a": {"x": np.array([1.0])}}
    assert nb.digest(tables, document={"a": 1, "b": 2}) == nb.digest(
        tables, document={"b": 2, "a": 1}
    )


def test_a_document_digest_changes_with_the_document():
    tables = {"a": {"x": np.array([1.0])}}
    assert nb.digest(tables, document={"a": 1}) != nb.digest(tables, document={"a": 2})
    assert nb.digest(tables, document={"a": 1}) != nb.digest(tables)


def test_a_document_digest_writes_nan_and_infinity():
    tables = {"a": {"x": np.array([1.0])}}
    assert re.fullmatch(
        r"[0-9a-f]{64}",
        nb.digest(tables, document={"v": float("nan"), "w": float("inf")}),
    )


def test_a_document_digest_raises_for_an_invalid_document():
    tables = {"a": {"x": np.array([1.0])}}
    with pytest.raises(TypeError, match="1"):
        nb.digest(tables, document={1: 0})
    with pytest.raises(TypeError, match="object"):
        nb.digest(tables, document={"a": object()})
    with pytest.raises(TypeError):
        nb.digest(tables, document=[1, 2])
