"""Example 4: run GeoMatrix on public LAS datasets (optional download).

GeoMatrix never assumes a dataset exists locally. This script either uses a
directory you already have, or - only when you pass ``--download`` - fetches a
few small example files from the **lasio** repository (MIT licence,
https://github.com/kinverarity1/lasio) into the directory you choose.

Run (requires ``pip install "geomatrix[well]"``)::

    python examples/well_logs/04_public_datasets.py --dir ./public_las --download
    python examples/well_logs/04_public_datasets.py --dir ./public_las

Other public sources with permissive licences include the FORCE 2020 machine
learning competition data (CC BY 4.0) and the Kansas Geological Survey
(public domain). Always check the licence of a dataset before redistributing it.
"""

from __future__ import annotations

import argparse
import urllib.request
import warnings
from pathlib import Path

from geomatrix.io.well import validate_las
from geomatrix.well import WellCollection

BASE_URL = "https://raw.githubusercontent.com/kinverarity1/lasio/master/tests/examples/"
FILES = ["1.2/sample.las", "2.0/sample_2.0.las", "6038187_v1.2.las"]


def download(directory: Path) -> None:
    """Download the example files into *directory* (skips existing files)."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = directory / name.replace("/", "_")
        if target.exists():
            continue
        print(f"downloading {name} ...")
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as response:
            target.write_bytes(response.read())


def main(argv: list[str] | None = None) -> int:
    """Run the example."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dir", type=Path, required=True, help="directory of LAS files"
    )
    parser.add_argument(
        "--download", action="store_true", help="fetch the example files"
    )
    args = parser.parse_args(argv)

    if args.download:
        download(args.dir)
    if not args.dir.is_dir():
        print(
            f"{args.dir} does not exist; use --download or point --dir at "
            "your LAS files."
        )
        return 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wells = WellCollection.from_directory(args.dir, on_error="warn")
    if not len(wells):
        print("No readable LAS files found.")
        return 1

    for path in sorted(args.dir.glob("*.las")):
        report = validate_las(path)
        print(
            f"{path.name}: {'valid' if report.is_valid else 'INVALID'}, "
            f"{len(report.warnings)} warning(s)"
        )

    print()
    print(wells.summary())
    print("\ncommon curves:", wells.common_curves())
    first = wells[0]
    print(f"\n{first.name}:")
    print(first.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
