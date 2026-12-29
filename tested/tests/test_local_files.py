"""temp_dirpath and temp_filepath empty and remove only what is inside the temp directory"""

import os
import tempfile

import pytest

from tested.local_files import temp_dirpath, temp_filepath


@pytest.fixture
def temp_and_outside(tmp_path, monkeypatch):
    """A temp directory of our own, and a folder with a file beside it"""
    temp_dir, outside = tmp_path / "temp", tmp_path / "outside"
    for folder in (temp_dir, outside):
        folder.mkdir()
        (folder / "keep.txt").write_text("keep")
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
    return temp_dir, outside


def _link(link, target):
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:  # Windows without the privilege
        pytest.skip("cannot make symbolic links here")


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"ensure_exists": None},
        {"ensure_exists": False},
        {"ensure_exists": False, "ensure_is_empty": None},
        {"ensure_exists": False, "ensure_is_empty": False},
    ],
    ids=str,
)
def test_a_folder_outside_is_left_alone(temp_and_outside, options):
    temp_dir, outside = temp_and_outside
    (outside / "empty").mkdir()
    for subpath in (
        str(outside),
        str(outside / "empty"),
        os.path.join("..", "outside"),
        os.path.join("a", "..", "..", "outside"),
    ):
        with pytest.raises(ValueError, match="temporary directory"):
            temp_dirpath(subpath, **options)
    assert (outside / "keep.txt").exists() and (outside / "empty").is_dir()


@pytest.mark.parametrize("subpath", ["", ".", os.path.join("a", ".."), ".."])
def test_the_temp_directory_itself_is_left_alone(temp_and_outside, subpath):
    temp_dir, outside = temp_and_outside
    (temp_dir / "a").mkdir()
    with pytest.raises(ValueError, match="temporary directory"):
        temp_dirpath(subpath)
    assert (temp_dir / "keep.txt").exists() and (outside / "keep.txt").exists()


def test_a_refused_folder_is_not_made_either(temp_and_outside):
    _, outside = temp_and_outside
    with pytest.raises(ValueError):
        temp_dirpath(str(outside / "new"))
    assert not (outside / "new").exists()


def test_a_folder_reached_through_a_link_is_judged_by_where_it_is(temp_and_outside):
    temp_dir, outside = temp_and_outside
    (outside / "sub").mkdir()
    (outside / "sub" / "keep.txt").write_text("keep")
    _link(temp_dir / "link", outside)
    with pytest.raises(ValueError, match="temporary directory"):
        temp_dirpath(os.path.join("link", "sub"))
    assert (outside / "sub" / "keep.txt").exists()


def test_the_path_alone_can_be_had_for_any_folder(temp_and_outside):
    _, outside = temp_and_outside
    assert temp_dirpath(str(outside), ensure_is_empty=False) == str(outside)
    assert (outside / "keep.txt").exists()


def test_folders_inside_are_emptied(temp_and_outside):
    temp_dir, _ = temp_and_outside
    for subpath in ("x", os.path.join("x", "y"), str(temp_dir / "z")):
        dirpath = temp_dirpath(subpath)
        with open(os.path.join(dirpath, "f"), "w"):
            pass
        assert os.listdir(temp_dirpath(subpath)) == []


def test_a_temp_directory_that_is_a_link(temp_and_outside, tmp_path, monkeypatch):
    temp_dir, _ = temp_and_outside
    _link(tmp_path / "temp_link", temp_dir)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp_link"))
    assert os.listdir(temp_dirpath("x")) == []
    with pytest.raises(ValueError):
        temp_dirpath(str(temp_dir))
    assert (temp_dir / "keep.txt").exists()


def test_removing_stops_at_the_temp_directory(temp_and_outside):
    temp_dir, _ = temp_and_outside
    (temp_dir / "keep.txt").unlink()  # the temp directory is otherwise empty
    temp_dirpath(os.path.join("a", "b", "c"))
    temp_dirpath(os.path.join("a", "b", "c"), ensure_exists=False)
    assert temp_dir.is_dir() and list(temp_dir.iterdir()) == []


def test_a_file_outside_is_not_removed(temp_and_outside):
    temp_dir, outside = temp_and_outside
    for filename in (
        str(outside / "keep.txt"),
        os.path.join("..", "..", "outside", "keep.txt"),
    ):
        assert os.path.isfile(temp_filepath(filename))
        with pytest.raises(ValueError, match="temporary directory"):
            temp_filepath(filename, ensure_file_does_not_exist=True)
    assert (outside / "keep.txt").exists()


def test_a_link_to_a_file_outside_is_removed_and_the_file_stays(temp_and_outside):
    temp_dir, outside = temp_and_outside
    _link(temp_dir / "link.txt", outside / "keep.txt")
    temp_filepath("link.txt", subdir="", ensure_file_does_not_exist=True)
    assert not (temp_dir / "link.txt").is_symlink()
    assert (outside / "keep.txt").exists()


def test_a_file_reached_through_a_link_is_judged_by_where_it_is(temp_and_outside):
    temp_dir, outside = temp_and_outside
    _link(temp_dir / "link", outside)
    with pytest.raises(ValueError, match="temporary directory"):
        temp_filepath("keep.txt", subdir="link", ensure_file_does_not_exist=True)
    assert (outside / "keep.txt").exists()


def test_a_refused_file_gets_no_folder(temp_and_outside):
    _, outside = temp_and_outside
    with pytest.raises(ValueError, match="temporary directory"):
        temp_filepath(str(outside / "new" / "f"), ensure_file_does_not_exist=True)
    assert not (outside / "new").exists()


def test_removing_in_a_temp_directory_that_is_a_link(
    temp_and_outside, tmp_path, monkeypatch
):
    temp_dir, _ = temp_and_outside
    _link(tmp_path / "temp_link", temp_dir)
    (temp_dir / "keep.txt").unlink()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp_link"))
    temp_dirpath(os.path.join("a", "b"))
    temp_dirpath(os.path.join("a", "b"), ensure_exists=False)
    assert temp_dir.is_dir() and list(temp_dir.iterdir()) == []


def test_removing_stops_at_a_link(temp_and_outside):
    temp_dir, _ = temp_and_outside
    (temp_dir / "n" / "m" / "k").mkdir(parents=True)
    _link(temp_dir / "link", temp_dir / "n")
    temp_dirpath(os.path.join("link", "m", "k"), ensure_exists=False)
    assert (temp_dir / "link").is_dir() and list((temp_dir / "n").iterdir()) == []


def test_a_path_that_ends_in_dots_is_judged_by_where_it_leads(temp_and_outside):
    temp_dir, _ = temp_and_outside
    (temp_dir / "a").mkdir()
    for subpath in ("a/..", "a/../", "a/../.", "./", "a/b/../.."):
        for options in ({}, {"ensure_exists": False, "ensure_is_empty": False}):
            with pytest.raises(ValueError, match="temporary directory"):
                temp_dirpath(subpath, **options)
    assert (temp_dir / "keep.txt").exists() and (temp_dir / "a").is_dir()


@pytest.mark.parametrize("subpath", ["link", "link/", "link/."])
@pytest.mark.parametrize("options", [{}, {"ensure_exists": False}], ids=str)
def test_a_link_to_a_folder_outside_is_not_a_way_there(
    temp_and_outside, subpath, options
):
    temp_dir, outside = temp_and_outside
    _link(temp_dir / "link", outside)
    with pytest.raises(ValueError, match="temporary directory"):
        temp_dirpath(subpath, **options)
    assert (outside / "keep.txt").exists()


@pytest.mark.parametrize("subpath", ["a/b", "a/b/", "x/../a/b"])
def test_the_empty_parents_go_and_the_temp_directory_stays(temp_and_outside, subpath):
    temp_dir, _ = temp_and_outside
    (temp_dir / "keep.txt").unlink()
    (temp_dir / "a" / "b").mkdir(parents=True)
    if subpath.startswith("x"):
        (temp_dir / "x").mkdir()
    temp_dirpath(subpath, ensure_exists=False)
    assert temp_dir.is_dir() and not (temp_dir / "a").exists()
