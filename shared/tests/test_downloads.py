"""Model downloads (shared/downloads.py) from small local release files, without GitHub.

A download must never replace or half-fill a model folder, because people share them.

    python -m pytest shared/tests/test_downloads.py
"""

import json

import pytest

from shared.downloads import download_release, pack_release, safe_name


@pytest.fixture
def release(tmp_path):
    """A tiny model folder packed like the real releases; returns (release.json, folder of release files)."""
    source = tmp_path / "trained"
    (source / "tokenizer").mkdir(parents=True)
    (source / "config.json").write_text('{"layers": 2}')
    (source / "tokenizer" / "vocab.txt").write_text("a\nb\n")
    pack_release(
        {"model": (source, "model/reranker", "reranker")},
        tmp_path / "release",
        "lab/repo",
        "v1",
    )
    return tmp_path / "release" / "release.json", tmp_path / "release"


def test_download_gives_the_same_files_and_a_second_run_does_nothing(
    release, tmp_path, capsys
):
    manifest, files = release
    download_release(manifest, tmp_path / "repo", source_dir=files)
    assert (
        tmp_path / "repo/model/reranker/tokenizer/vocab.txt"
    ).read_text() == "a\nb\n"
    assert json.loads((tmp_path / "repo/model/reranker/config.json").read_text()) == {
        "layers": 2
    }
    download_release(manifest, tmp_path / "repo", source_dir=files)
    assert "already up to date" in capsys.readouterr().out


def test_a_changed_model_folder_is_never_replaced(release, tmp_path):
    manifest, files = release
    download_release(manifest, tmp_path / "repo", source_dir=files)
    (tmp_path / "repo/model/reranker/config.json").write_text("my own edit")
    with pytest.raises(ValueError, match="differs from the release"):
        download_release(manifest, tmp_path / "repo", source_dir=files)
    assert (tmp_path / "repo/model/reranker/config.json").read_text() == "my own edit"


def test_a_damaged_download_installs_nothing(release, tmp_path):
    manifest, files = release
    archive = files / "reranker.tar"
    archive.write_bytes(archive.read_bytes()[:-10] + b"x" * 10)
    with pytest.raises(ValueError, match="damaged or incomplete"):
        download_release(manifest, tmp_path / "repo", source_dir=files)
    assert not (tmp_path / "repo/model/reranker").exists()


@pytest.mark.parametrize("name", ["/etc/passwd", "../outside", "model/../../outside"])
def test_paths_outside_the_folder_are_refused(name):
    with pytest.raises(ValueError):
        safe_name(name)
