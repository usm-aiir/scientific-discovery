"""Get saved models: our fine-tuned ones from GitHub releases, and public ones from Hugging Face.

A part's release.json (for example figure_retrieval/release.json) lists each model folder, the
files to download for it (big folders are split into parts, because GitHub allows at most 2 GiB
per file) and the size and checksum of every file inside. A download is checked before it is put
in place, and an existing folder is never replaced. Each part has a small assets.py that uses this:

    python -m figure_retrieval.assets download
"""

import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.request import urlopen

PART_SIZE = 1900 * 1024**2  # under GitHub's 2 GiB limit per file
CHUNK = 1024 * 1024


def file_info(path):
    """Size and SHA-256 checksum of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return {"size_bytes": Path(path).stat().st_size, "sha256": digest.hexdigest()}


def safe_name(name):
    """Refuse absolute paths and '..', so a download can only write inside its folder."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or str(path) != name:
        raise ValueError(f"Unsafe path in release: {name}")
    return name


def pack_release(folders, output, repository, tag):
    """Pack model folders into release files under output, and write release.json and SHA256SUMS.

    folders: {key: (source folder, folder the download goes to, archive name)}. Upload every file in
    output except release.json to the GitHub release, then copy release.json into the part's folder.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"repository": repository, "tag": tag, "models": {}}
    for key, (source, directory, name) in folders.items():
        source = Path(source)
        paths = sorted(p for p in source.rglob("*") if p.is_file())
        if any(p.is_symlink() for p in source.rglob("*")):
            raise ValueError(f"{source} contains symbolic links")
        files = {
            f"{directory}/{p.relative_to(source).as_posix()}": file_info(p)
            for p in paths
        }

        archive = output / f"{name}.tar"
        with tarfile.open(archive, "x", format=tarfile.PAX_FORMAT) as tar:
            for path, arcname in zip(paths, files):
                entry = tar.gettarinfo(path, arcname)
                (
                    entry.mtime,
                    entry.uid,
                    entry.gid,
                    entry.uname,
                    entry.gname,
                    entry.mode,
                ) = 0, 0, 0, "", "", 0o644
                with path.open("rb") as stream:
                    tar.addfile(entry, stream)
        if {
            f"{directory}/{p.relative_to(source).as_posix()}": file_info(p)
            for p in paths
        } != files:
            raise ValueError(f"{source} changed while it was being packed")

        parts = [archive]
        if archive.stat().st_size > PART_SIZE:
            parts = []
            with archive.open("rb") as stream:
                for number, block in enumerate(
                    iter(lambda: stream.read(PART_SIZE), b"")
                ):
                    part = output / f"{name}.tar.part{number}"
                    part.write_bytes(block)
                    parts.append(part)
            archive.unlink()
        manifest["models"][key] = {
            "directory": directory,
            "files": files,
            "parts": [{"filename": p.name, **file_info(p)} for p in parts],
        }
        print(f"{key}: {len(files)} files in {len(parts)} release file(s)", flush=True)

    (output / "release.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "SHA256SUMS").write_text(
        "".join(
            f"{part['sha256']}  {part['filename']}\n"
            for model in manifest["models"].values()
            for part in model["parts"]
        )
    )
    return manifest


def matches(root, model):
    """True if the folder holds exactly the released files, False if it is missing, else an error."""
    folder = root / model["directory"]
    if not folder.exists():
        return False
    found = {
        f"{model['directory']}/{p.relative_to(folder).as_posix()}": p
        for p in folder.rglob("*")
        if p.is_file()
    }
    if set(found) != set(model["files"]) or any(
        file_info(p) != model["files"][n] for n, p in found.items()
    ):
        raise ValueError(
            f"{folder} exists but differs from the release; move it away first"
        )
    return True


def fetch(manifest, part, target, source_dir):
    """Copy one release file from source_dir, or download it from GitHub, and check it."""
    if source_dir is not None:
        shutil.copyfile(Path(source_dir) / safe_name(part["filename"]), target)
    else:
        url = f"https://github.com/{manifest['repository']}/releases/download/{manifest['tag']}/{part['filename']}"
        print(
            f"Downloading {part['filename']} ({part['size_bytes'] / 1e9:.1f} GB) ...",
            flush=True,
        )
        try:
            with urlopen(url, timeout=60) as stream, open(target, "xb") as out:
                shutil.copyfileobj(stream, out, CHUNK)
        except HTTPError as error:
            raise ValueError(
                f"Could not download {url} ({error.code}). If the repository is private, "
                "download the release files by hand and use --from-dir."
            ) from error
    if file_info(target) != {k: part[k] for k in ("size_bytes", "sha256")}:
        raise ValueError(
            f"{part['filename']} is damaged or incomplete; run the download again"
        )


def download_release(manifest_path, root, *, only=None, source_dir=None):
    """Download the models listed in a release.json into root, checking every file."""
    manifest = json.loads(Path(manifest_path).read_text())
    root = Path(root)
    for key, model in manifest["models"].items():
        if only not in (None, key):
            continue
        for name in (
            model["directory"],
            *model["files"],
            *(p["filename"] for p in model["parts"]),
        ):
            safe_name(name)
        if matches(root, model):
            print(
                f"{key}: {root / model['directory']} is already up to date", flush=True
            )
            continue
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".download-", dir=root) as temporary:
            staging = Path(temporary)
            archive = staging / "archive.tar"
            with archive.open("xb") as out:
                for part in model["parts"]:
                    piece = staging / "part"
                    fetch(manifest, part, piece, source_dir)
                    with piece.open("rb") as stream:
                        shutil.copyfileobj(stream, out, CHUNK)
                    piece.unlink()
            with tarfile.open(archive) as tar:
                for member in tar:
                    if member.name not in model["files"] or not member.isfile():
                        raise ValueError(
                            f"Unexpected file in the release: {member.name}"
                        )
                    path = staging / "files" / member.name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as stream, path.open("xb") as out:
                        shutil.copyfileobj(stream, out, CHUNK)
            matches(staging / "files", model)  # every file present and correct
            destination = root / model["directory"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            (staging / "files" / model["directory"]).rename(destination)
        print(f"{key}: downloaded to {destination}", flush=True)


def hf_model(name, revision=None):
    """Local folder of a Hugging Face model; the pinned revision is downloaded on first use.

    Models are kept in the Hugging Face cache (HF_HOME). A folder path is used as it is.
    """
    if Path(name).expanduser().is_dir():
        return str(Path(name).expanduser())
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    try:
        return snapshot_download(name, revision=revision)
    except GatedRepoError as error:
        raise RuntimeError(
            f"{name} needs permission: accept its license on https://huggingface.co/{name}, "
            "then log in once with `hf auth login`."
        ) from error
