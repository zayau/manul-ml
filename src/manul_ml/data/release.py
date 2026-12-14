"""The CC0 release of Purevjav et al. (2025) on Dryad, and how Manul gets it.

The release (doi:10.5061/dryad.bg79cnpmz) is about 5 GB. Dryad blocks
downloads from scripts, so it is downloaded once in a browser and unzipped.
``fetch`` then copies in only the files Manul needs and checks each against
the SHA-256 hash in ``FILES``.

The hash check is what makes Manul's tables reproducible. A file that was
edited, cut short by a broken download or replaced by a later version of the
release has a different hash, and ``fetch`` stops instead of building tables
from the wrong bytes.
"""

import hashlib
import shutil
from pathlib import Path

from manul_ml import paths

DOI = "10.5061/dryad.bg79cnpmz"

# The files Manul uses, and the SHA-256 hash of each as published. To add a
# file, hash a fresh copy with sha256() below, or `shasum -a 256` in a terminal.
FILES = {
    "wrk_soum.dta": "aefa5a034bae225c852a972d37d4cfa97ec7c24d33efd404d835dcbfda49698d",
    "mn_soum_db.dta": "416757e04315b2617fb92ab503df6392dbe4cb2307b7d034103e9a8b7edeee86",
    "mn_soum_xy.dta": "5bf3e34c30b3f5f825c3d3f25d506233c4c7810940efd2be6f213e604d3ff7ec",
}

# Hash files 1 MB at a time, so even the 5 GB pasture map never has to fit in
# memory.
CHUNK = 1 << 20


class ReleaseError(Exception):
    """A release file is missing, found more than once, or has the wrong hash."""


def sha256(path: Path) -> str:
    """Return the SHA-256 hash of a file, as 64 hexadecimal characters."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def fetch(
    source: Path, dest: Path | None = None, files: dict[str, str] = FILES
) -> list[Path]:
    """Copy the release files from ``source`` into ``dest``, checking each hash.

    ``source`` is the unzipped Dryad download, or any folder that holds the
    files, such as the desertification study's copy. Files are found by name
    at any depth, so the folder layout does not matter. ``dest`` defaults to
    ``paths.RAW_DIR``.

    Running it again is safe: a file already in ``dest`` with the right hash is
    left alone. Returns the paths of the files in ``dest``.

    Raises ``ReleaseError`` when a file is not under ``source``, is there more
    than once (so we can't tell which copy to trust), or has the wrong hash. A
    file that fails is not copied.
    """
    source = Path(source)
    # Read paths.RAW_DIR when fetch runs, not when this module is imported, so
    # tests and scripts can point it somewhere else.
    dest = Path(dest) if dest is not None else paths.RAW_DIR
    dest.mkdir(parents=True, exist_ok=True)

    out = []
    for name, expected in files.items():
        target = dest / name
        if target.is_file() and sha256(target) == expected:
            out.append(target)  # fetched before and still intact
            continue

        matches = [p for p in source.rglob(name) if p.is_file()]
        if not matches:
            raise ReleaseError(
                f"{name} not found under {source}. "
                "Unzip the Dryad download, and any zip inside it, first."
            )
        if len(matches) > 1:
            found = ", ".join(str(p) for p in matches)
            raise ReleaseError(
                f"{name} found {len(matches)} times under {source}: {found}"
            )
        (match,) = matches  # exactly one, as checked above
        if (actual := sha256(match)) != expected:
            raise ReleaseError(f"{match} has sha256 {actual}, expected {expected}")

        shutil.copyfile(match, target)
        out.append(target)
    return out


def raw_file(name: str, raw_dir: Path | None = None) -> Path:
    """Return the path of a fetched release file, in ``raw_dir`` or ``paths.RAW_DIR``.

    The readers get every path through this, so a missing file always gives
    the same message, saying how to fix it.
    """
    path = (Path(raw_dir) if raw_dir is not None else paths.RAW_DIR) / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Run uv run python -m manul_ml.data fetch FOLDER first."
        )
    return path
