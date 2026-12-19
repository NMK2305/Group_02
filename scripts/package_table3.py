"""Bundle only the baseline code and six verified benchmark archives for Colab."""

from zipfile import ZipFile, ZIP_DEFLATED

from scripts.table3_run import DATASETS, digest
from src.data import DATASETS as registry
from src.data.download import PROJECT, atomic_output, download


def build(destination=PROJECT / "dist/table3-colab.zip"):
    """Create a self-contained archive without credentials, downloaded weights or logs."""
    files = [p for name in ("baselines", "src") for p in (PROJECT / name).rglob("*.py")]
    files.extend(
        PROJECT / p
        for p in (
            "configs/datasets.json",
            "configs/table3.csv",
            "scripts/table3_run.py",
            "tests/test_table3.py",
        )
    )
    files.extend(download(registry[ds], offline=True) for ds in DATASETS)
    with atomic_output(destination) as tmp, ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for f in sorted(files):
            if f.is_symlink() or not f.resolve().is_relative_to(PROJECT):
                raise ValueError(f)
            z.write(f, f.relative_to(PROJECT).as_posix())
        for init in ("tests/__init__.py", "scripts/__init__.py"):
            z.writestr(init, "")
    print(destination, digest(destination))
    return destination


if __name__ == "__main__":
    build()
