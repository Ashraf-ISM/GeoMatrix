"""Example 3: depth handling and multi-well management.

Run (requires ``pip install "geomatrix[well]"``)::

    python examples/well_logs/03_depth_and_multiwell.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from geomatrix.io.well import write_las
from geomatrix.well import Well, WellCollection

from _synthetic import make_demo_well


def main() -> int:
    """Run the example."""
    # --- messy depth: unsorted + repeated samples ------------------------------
    depth = np.array([1000.0, 1000.5, 1000.5, 1001.0, 1001.5, 1001.25])
    gr = np.array([50.0, 52.0, 54.0, 56.0, 60.0, 58.0])
    messy = Well("MESSY", depth, {"GR": gr})
    print(
        "sorted?", messy.is_sorted, "| duplicate depths:", messy.find_duplicate_depths()
    )

    clean = messy.sort_by_depth().resolve_duplicate_depths("mean")
    print("clean depth:", clean.depth.tolist())
    print("clean GR   :", clean.get_curve("GR").tolist())
    print("original untouched:", messy.depth.tolist())

    # --- resampling never invents data -------------------------------------------
    well = make_demo_well()
    fine = well.resample(0.25)
    print(f"\nresampled {well.n_samples} -> {fine.n_samples} samples")
    print("GR gap stays empty:", bool(np.isnan(fine.get_curve("GR").iloc[80:90]).all()))

    # --- depth alignment across wells (also converts units) ----------------------
    other = make_demo_well("DEMO-2", top=1010.0, n=300, step=0.6, seed=1).to_depth_unit(
        "ft"
    )
    aligned = well.align_to(other)
    print(
        f"\nDEMO-1 aligned onto the DEMO-2 grid: unit={aligned.depth_unit}, "
        f"n={aligned.n_samples}"
    )

    # --- multiple wells --------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, curves in enumerate(
            (["GR", "RHOB", "NPHI", "RT"], ["GR", "RHOB"], ["GR", "NPHI"])
        ):
            w = make_demo_well(
                f"WELL-{i + 1:02d}", top=900.0 + 50 * i, seed=i
            ).select_curves(curves)
            files.append(Path(tmp) / f"well_{i + 1:02d}.las")
            write_las(w, files[-1])

        wells = WellCollection.from_files(files)
        print("\nwells         :", wells.names)
        print("common curves :", wells.common_curves())
        print("missing RHOB  :", wells.missing_curves(["RHOB"]))
        print(wells.curve_availability())
        print(wells.summary())

        stacked = (
            wells.select_curves(wells.common_curves()).resample(1.0).to_dataframe()
        )
        print("\nstacked dataframe:", stacked.shape, stacked.index.names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
