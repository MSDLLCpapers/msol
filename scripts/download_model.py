"""Download one released MSol model from Zenodo and unpack it for prediction.

Each paper cross-validation cell is published as
``msol-models-msol-seed{S}_fold{F}.tar.gz``. The archive is checked against the
record's MD5 and, when ``MANIFEST.sha256`` is published, its SHA-256 before it
is unpacked into ``--dest`` (an MSol directory with ``endpoint_autogluon/``).
Use ``--archive`` to unpack an archive that was already downloaded.
"""

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ZENODO_API = "https://zenodo.org/api/records/{record}"
DEFAULT_RECORD = None  # Set to the published Zenodo record ID.
DEFAULT_CELL = "seed100_fold0"
CHUNK = 8 * 1024 * 1024


def archive_name(cell):
    return f"msol-models-msol-{cell}.tar.gz"


def _get_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def _digests(path):
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def _manifest_sha256(text, name):
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and Path(parts[1]).name == name:
            return parts[0]
    return None


def download(record, cell, directory):
    """Download one cell archive into ``directory``; return its verified path."""
    files = {f["key"]: f for f in _get_json(ZENODO_API.format(record=record))["files"]}
    name = archive_name(cell)
    if name not in files:
        cells = sorted(
            k.removeprefix("msol-models-msol-").removesuffix(".tar.gz")
            for k in files
            if k.startswith("msol-models-msol-")
        )
        raise SystemExit(f"{name} is not in record {record}; available: {cells}")
    entry = files[name]
    target = Path(directory) / name
    print(f"Downloading {name} ({entry['size'] / 1e9:.1f} GB)", file=sys.stderr)
    with urllib.request.urlopen(entry["links"]["self"], timeout=60) as response:
        with open(target, "wb") as handle:
            shutil.copyfileobj(response, handle, CHUNK)
    expected_sha256 = None
    if "MANIFEST.sha256" in files:
        with urllib.request.urlopen(
            files["MANIFEST.sha256"]["links"]["self"], timeout=60
        ) as response:
            expected_sha256 = _manifest_sha256(response.read().decode(), name)
    verify(target, entry["checksum"].removeprefix("md5:"), expected_sha256)
    return target


def verify(path, md5=None, sha256=None):
    actual_md5, actual_sha256 = _digests(path)
    if md5 is not None and actual_md5 != md5:
        raise SystemExit(f"MD5 mismatch for {path}: {actual_md5} != {md5}")
    if sha256 is not None and actual_sha256 != sha256:
        raise SystemExit(f"SHA-256 mismatch for {path}: {actual_sha256} != {sha256}")


def unpack(archive, dest, force=False):
    """Unpack the single ``seed*_fold*`` directory in ``archive`` to ``dest``."""
    dest = Path(dest)
    if dest.exists():
        if not force:
            raise SystemExit(f"{dest} exists; pass --force to replace it")
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        roots = [p for p in Path(tmp).iterdir() if p.is_dir()]
        if len(roots) != 1 or not (roots[0] / "msol_state.pkl").is_file():
            raise SystemExit(f"{archive} is not an MSol model archive")
        roots[0].rename(dest)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", default=DEFAULT_RECORD, help="Zenodo record ID.")
    parser.add_argument(
        "--cell", default=DEFAULT_CELL, help="CV cell, e.g. seed100_fold0."
    )
    parser.add_argument("--dest", type=Path, default=Path("artifacts/msol"))
    parser.add_argument("--archive", type=Path, help="Unpack this local archive.")
    parser.add_argument("--sha256", help="Expected SHA-256 for --archive.")
    parser.add_argument("--force", action="store_true", help="Replace --dest.")
    args = parser.parse_args(argv)
    if args.archive is not None:
        verify(args.archive, sha256=args.sha256)
        print(unpack(args.archive, args.dest, args.force))
        return
    if args.record is None:
        parser.error("--record is required until the Zenodo record is published")
    with tempfile.TemporaryDirectory() as tmp:
        archive = download(args.record, args.cell, tmp)
        print(unpack(archive, args.dest, args.force))


if __name__ == "__main__":
    main()
