import os
import pathlib
import stat
import subprocess
import sys

import numpy as np
import pytest

import nimblend as nb

FORMS = ["t.npz", "t"]


def table():
    return {
        "i": np.array([1, -2], dtype=np.int64),
        "u": np.array([1, 2], dtype=np.uint8),
        "f": np.array([0.5, np.inf]),
        "b": np.array([True, False]),
        "s": np.array(["Zürich", "a"]),
        "d": np.array(["2030-01-01T00", "2030-01-02T00"], dtype="datetime64[s]"),
        "m": np.array([3, 4], dtype="timedelta64[h]"),
    }


@pytest.mark.parametrize("name", FORMS)
def test_tables_round_trip(tmp_path, name):
    nb.write_tables(tmp_path / name, {"one": table()})
    got = nb.read_tables(tmp_path / name)["one"]
    assert list(got) == list(table())
    for field, given in table().items():
        assert got[field].tolist() == given.tolist(), field
    assert got["i"].dtype == np.int64 and got["u"].dtype == np.int64
    assert got["s"].dtype.kind == "U"
    assert got["d"].dtype == np.dtype("datetime64[s]")
    assert got["m"].dtype == np.dtype("timedelta64[h]")


@pytest.mark.parametrize("name", FORMS)
def test_an_empty_table_round_trips(tmp_path, name):
    empty = {k: v[:0] for k, v in table().items()}
    nb.write_tables(tmp_path / name, {"e": empty})
    got = nb.read_tables(tmp_path / name)["e"]
    kinds = {k: ("i" if k == "u" else v.dtype.kind) for k, v in empty.items()}
    assert {k: (v.size, v.dtype.kind) for k, v in got.items()} == {
        k: (0, kind) for k, kind in kinds.items()
    }


def test_the_digest_is_equal_for_both_forms(tmp_path):
    tables = {"one": table(), "two": {"x": np.array(["p"]), "value": np.array([1.0])}}
    nb.write_tables(tmp_path / "t.npz", tables)
    nb.write_tables(tmp_path / "t", tables)
    assert (
        nb.digest(nb.read_tables(tmp_path / "t.npz"))
        == nb.digest(nb.read_tables(tmp_path / "t"))
        == nb.digest(tables)
    )


def test_a_directory_of_parquet_files_is_replaced(tmp_path):
    nb.write_tables(tmp_path / "t", {"a": table(), "b": table()})
    nb.write_tables(tmp_path / "t", {"a": table()})
    assert list(nb.read_tables(tmp_path / "t")) == ["a"]


def test_a_directory_with_another_file_raises(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "notes.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        nb.write_tables(tmp_path / "t", {"a": table()})
    assert (tmp_path / "t" / "notes.txt").read_text() == "keep"


def test_a_failed_rename_keeps_the_earlier_directory(tmp_path, monkeypatch):
    target = tmp_path / "t"
    nb.write_tables(target, {"a": table()})
    rename = pathlib.Path.rename
    failed = []

    def rename_to_target_once(self, destination):
        if not failed and pathlib.Path(destination) == target:
            failed.append(destination)
            raise OSError("rename failed")
        return rename(self, destination)

    monkeypatch.setattr(pathlib.Path, "rename", rename_to_target_once)
    with pytest.raises(OSError):
        nb.write_tables(target, {"b": table()})
    monkeypatch.undo()
    assert list(nb.read_tables(target)) == ["a"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t"]


def test_a_failed_archive_write_keeps_the_earlier_archive(tmp_path, monkeypatch):
    target = tmp_path / "t.npz"
    nb.write_tables(target, {"a": table()})

    def write_array(*args, **kwargs):
        raise OSError("write failed")

    with monkeypatch.context() as patch:
        patch.setattr(np.lib.format, "write_array", write_array)
        with pytest.raises(OSError):
            nb.write_tables(target, {"b": table()})
    assert list(nb.read_tables(target)) == ["a"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t.npz"]


@pytest.mark.parametrize("name", FORMS)
def test_the_target_has_the_mode_of_a_created_file_or_directory(tmp_path, name):
    target = tmp_path / name
    reference = tmp_path / ("ref.npz" if name == "t.npz" else "refdir")
    if name == "t.npz":
        reference.touch()
    else:
        reference.mkdir()
    expected = stat.S_IMODE(os.stat(reference).st_mode)
    nb.write_tables(target, {"a": table()})
    assert stat.S_IMODE(os.stat(target).st_mode) == expected
    nb.write_tables(target, {"a": table()})
    assert stat.S_IMODE(os.stat(target).st_mode) == expected


@pytest.mark.parametrize("bad", ["", "a/b", "a b", "../a"])
def test_an_invalid_table_name_raises(tmp_path, bad):
    with pytest.raises(ValueError):
        nb.write_tables(tmp_path / "t", {bad: table()})


def test_parquet_without_pyarrow_raises_import_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ImportError, match=r"install nimblend\[parquet\]"):
        nb.write_tables(tmp_path / "t", {"a": table()})
    nb.write_tables(tmp_path / "t.npz", {"a": table()})


def test_importing_nimblend_does_not_import_pyarrow():
    code = "import sys, nimblend; print('pyarrow' in sys.modules)"
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("name", FORMS)
def test_a_non_ascii_name_round_trips(tmp_path, name):
    nb.write_tables(
        tmp_path / name,
        {"η": {"Zürich": np.array(["Zürich"]), "value": np.array([1.0])}},
    )
    got = nb.read_tables(tmp_path / name)
    assert list(got) == ["η"] and got["η"]["Zürich"].tolist() == ["Zürich"]


@pytest.mark.parametrize("name", FORMS)
def test_every_time_unit_round_trips(tmp_path, name):
    tables = {
        u: {
            "d": np.array([1, 2], dtype=f"datetime64[{u}]"),
            "m": np.array([1, 2], dtype=f"timedelta64[{u}]"),
        }
        for u in ["D", "h", "m", "s", "ms", "us", "ns"]
    }
    nb.write_tables(tmp_path / name, tables)
    got = nb.read_tables(tmp_path / name)
    for u, fields in tables.items():
        for f, given in fields.items():
            assert (
                got[u][f].dtype == given.dtype and got[u][f].tolist() == given.tolist()
            ), (u, f)
    assert nb.digest(got) == nb.digest(tables)
