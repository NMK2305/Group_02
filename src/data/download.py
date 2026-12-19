"""Pinned graph archives and verified, atomic downloads."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / "data"


@dataclass(frozen=True)
class DatasetSpec:
    """Source identity, measured dimensions, and DCRN Table 2 edge count."""

    name: str
    url: str
    filename: str
    format: str
    sha256: str
    nodes: int
    features: int
    edges: int
    classes: int
    paper_edges: int | None


DATASETS = {
    name: DatasetSpec(name=name, **values)
    for name, values in json.loads(
        (PROJECT / "configs/datasets.json").read_text(encoding="utf-8")
    ).items()
}


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """Yield a temporary path and publish it only after a successful write.

    Args:
        path: Final destination; its parent directory is created if needed.

    Yields:
        Temporary file in the same directory. It replaces path when the block
        exits normally and is deleted otherwise.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        yield partial
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def _verify(path: Path, spec: DatasetSpec) -> None:
    """Raise if the bytes at path differ from the registered archive."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec.sha256:
        raise ValueError(
            f"{spec.name}: SHA-256 mismatch for {spec.filename}, "
            f"expected {spec.sha256}, received {digest}. Check the source "
            "and move any invalid local file aside before retrying."
        )


def download(
    spec: DatasetSpec, root: Path = DEFAULT_ROOT, *, offline: bool = False
) -> Path:
    """Return a verified archive under root/raw, fetching missing files unless offline.

    The dataset spec pins the download URL and digest. A failed transfer never
    replaces an existing file or leaves a partial archive at the destination.

    Args:
        spec: Registered dataset with URL, file name and SHA-256.
        root: Data directory; the archive is stored in root/raw.
        offline: Raise instead of downloading when the archive is missing.

    Returns:
        Path of the verified archive.

    Raises:
        FileNotFoundError: If offline and the archive is missing.
        ValueError: If the bytes do not match the registered SHA-256.
    """
    path = Path(root) / "raw" / spec.filename
    if path.exists():
        _verify(path, spec)
        return path
    if offline:
        raise FileNotFoundError(f"{path} is missing. Run once without --offline.")
    request = Request(spec.url, headers={"User-Agent": "DCRN-reproduction/0.1"})
    with atomic_output(path) as partial:
        with urlopen(request, timeout=90) as response, partial.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        _verify(partial, spec)
    return path
