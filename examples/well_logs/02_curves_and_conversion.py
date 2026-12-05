"""Example 2: curve management and data conversion.

Shows that editing never touches the original well, curves are never silently
overwritten, and a well converts to pandas and back to LAS.

Run (requires ``pip install "geomatrix[well]"``)::

    python examples/well_logs/02_curves_and_conversion.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from geomatrix.exceptions import DuplicateCurveError
from geomatrix.io.well import read_las, write_las
from geomatrix.well import Well

from _synthetic import make_demo_well


def main() -> int:
    """Run the example."""
    well = make_demo_well()

    # --- curve management: every edit returns a NEW well -------------------
    renamed = well.rename_curves({"RT": "ILD"})
    selected = renamed.select_curves(["GR", "ILD"])
    with_gr_norm = selected.add_curve(
        "GR_N",
        (selected.get_curve("GR") - 70) / 35,
        unit="",
        description="Normalised GR (illustrative)",
    )
    print("original curves :", well.curves)
    print("after edits     :", with_gr_norm.curves)

    try:
        with_gr_norm.add_curve("GR_N", np.zeros(well.n_samples))
    except DuplicateCurveError as exc:
        print("refused to overwrite silently ->", exc)

    print("comparison GR vs GR_N:")
    cmp = with_gr_norm.compare_curves("GR", "GR_N")
    print(f"  correlation={cmp.correlation:.3f}, units match={cmp.units_match}")

    # --- pandas round trip ---------------------------------------------------
    df = well.to_dataframe()
    print("\nDataFrame:", df.shape, "index =", df.index.name)
    print(df.head(3))
    back = Well.from_dataframe(df)
    print("round trip identical:", back.equals(well))

    # --- LAS export / import ---------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "exported.las"
        write_las(with_gr_norm, out)
        reread = read_las(out)
        print("\nre-read curves:", reread.curves)
        print("GR unit kept   :", reread.get_curve_info("GR").unit)
        print("NaN gap kept   :", int(reread.get_curve("GR").isna().sum()), "samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
