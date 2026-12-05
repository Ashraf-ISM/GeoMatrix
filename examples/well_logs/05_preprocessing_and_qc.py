"""Example 5: preprocessing and quality control of a well log.

Run (requires ``pip install "geomatrix[well]"``)::

    python examples/well_logs/05_preprocessing_and_qc.py

The synthetic well gets a spike and a gap added so there is something to find.
Every step returns a *new* well; the original is never modified, and each step
is recorded in ``well.history``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from geomatrix.well import Normalizer, WellCollection

from _synthetic import make_demo_well


def main() -> int:
    """Run the example."""
    raw = make_demo_well()
    values = raw.get_curve("RHOB").to_numpy().copy()
    values[200] = 9.0  # an impossible density spike
    raw = raw.add_curve(
        "RHOB",
        values,
        unit="G/CC",
        description="Bulk density (synthetic)",
        overwrite=True,
    )

    # 1. Quality control BEFORE touching anything
    expected = ["GR", "RHOB", "NPHI", "DT"]
    report = raw.qc_report(expected_curves=expected)
    print(report, "\n")

    # 2. Missing data: where, how big?
    print(
        raw.missing_report().curves[["n_missing", "pct_missing", "largest_gap"]], "\n"
    )

    # 3. Outliers: DETECT first, look, then mask explicitly
    flags = raw.detect_outliers("modified_zscore", ["RHOB"])
    print(flags.summary())
    print("flagged depths:", flags.flagged_depths("RHOB"), "\n")
    masked = raw.mask_outliers(flags)

    # 4. Fill ONLY gaps up to 2 m thick (the 8-sample GR gap is 4 m: left alone)
    preview = masked.fill_missing(max_gap=2.0)
    print(
        "GR gap still missing :", int(preview.get_curve("GR").isna().sum()), "samples"
    )
    print(
        "RHOB spike refilled  :",
        int(preview.get_curve("RHOB").isna().sum()),
        "missing left",
    )
    filled = masked.fill_missing(max_gap=4.5, method={"GR": "linear"})

    # 5. Smooth, keeping the raw curve next to the smoothed one
    smooth = filled.smooth("gaussian", ["GR"], sigma=2.0, suffix="_SM")
    print("curves:", smooth.curves)

    # 6. Normalise with parameters fitted on THIS well; reuse them elsewhere
    norm = Normalizer("robust").fit(smooth, ["GR_SM", "RHOB", "NPHI"])
    scaled = norm.transform(smooth)
    print(
        "fitted parameters:", {c: round(p["scale"], 4) for c, p in norm.params.items()}
    )
    restored = norm.inverse_transform(scaled)
    print(
        "inverse transform exact:",
        abs(restored.get_curve("RHOB") - smooth.get_curve("RHOB")).max() < 1e-9,
    )

    # 7. QC AFTER, and a machine-readable report
    after = filled.qc_report(expected_curves=expected)
    print(
        f"\nerrors {len(report.errors)} -> {len(after.errors)} "
        "(DT is genuinely absent), "
        f"warnings {len(report.warnings)} -> {len(after.warnings)}"
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "qc.json"
        after.to_json(out)
        print("JSON keys:", sorted(json.loads(out.read_text()))[:5], "...")

    # 8. Align several wells onto one depth grid
    other = make_demo_well("DEMO-2", top=1010.0, n=300, step=0.6, seed=1)
    aligned = WellCollection([filled, other]).align(0.5)
    a, b = aligned.wells
    print(
        "\naligned depth identical:",
        bool((a.depth == b.depth).all()),
        "| samples:",
        a.n_samples,
    )

    print("\nProcessing history of the final well:")
    for step in smooth.history:
        print(f"  - {step.operation}: {step.notes or step.parameters}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
