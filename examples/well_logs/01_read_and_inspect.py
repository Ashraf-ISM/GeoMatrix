"""Example 1: read a LAS file, inspect it, and validate it.

Run (requires ``pip install "geomatrix[well]"``)::

    python examples/well_logs/01_read_and_inspect.py              # synthetic well
    python examples/well_logs/01_read_and_inspect.py my_well.las  # your own file

With no argument a synthetic LAS file is generated in a temporary directory, so
the example never depends on data being present locally.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from geomatrix.io.well import detect_las_version, read_las, validate_las, write_las

from _synthetic import make_demo_well


def main(argv: list[str] | None = None) -> int:
    """Run the example."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "las", nargs="?", type=Path, help="LAS file (default: synthetic)"
    )
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        path = args.las
        if path is None:
            path = Path(tmp) / "demo_1.las"
            write_las(make_demo_well(), path)
            print(f"(generated synthetic file {path.name})\n")

        print("LAS version :", detect_las_version(path))
        print(validate_las(path), "\n")

        well = read_las(path)
        print(well, "\n")
        print(well.summary(), "\n")

        print("Curves      :", well.curves)
        print("Units       :", well.curve_units())
        print("GR info     :", well.get_curve_info("GR") if "GR" in well else "n/a")
        print(
            "Metadata    :",
            {k: v for k, v in well.metadata.items() if v not in ("", None)},
        )
        print("Empty curves:", well.empty_curves())
        print("Missing     :", well.missing_curves(["GR", "RHOB", "NPHI", "DT"]))

        sampling = well.sampling
        print(
            f"\nSampling: step={sampling.step:g} {well.depth_unit}, "
            f"regular={sampling.is_regular}, duplicates={sampling.n_duplicates}, "
            f"gaps={sampling.n_gaps}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
