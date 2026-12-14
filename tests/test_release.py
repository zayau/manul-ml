"""Tests for fetch that need no data, so they run on CI too."""

import hashlib

import pytest

from manul_ml.data.release import ReleaseError, fetch


def write(path, content: bytes) -> str:
    """Write a small fake release file and return its SHA-256 hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def test_fetch_finds_a_file_at_any_depth_and_copies_it(tmp_path):
    expected = write(tmp_path / "download" / "data" / "a.dta", b"published")

    copied = fetch(tmp_path / "download", tmp_path / "raw", {"a.dta": expected})

    assert copied == [tmp_path / "raw" / "a.dta"]
    assert copied[0].read_bytes() == b"published"


def test_fetch_refuses_a_file_with_the_wrong_hash(tmp_path):
    write(tmp_path / "download" / "a.dta", b"edited")

    with pytest.raises(ReleaseError, match="sha256"):
        fetch(tmp_path / "download", tmp_path / "raw", {"a.dta": "0" * 64})
    assert not (tmp_path / "raw" / "a.dta").exists()


def test_fetch_names_the_missing_file(tmp_path):
    (tmp_path / "download").mkdir()

    with pytest.raises(ReleaseError, match="b.dta not found"):
        fetch(tmp_path / "download", tmp_path / "raw", {"b.dta": "0" * 64})
