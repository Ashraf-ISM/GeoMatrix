"""Run every well-log example script end to end (requires ``lasio``)."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("lasio")

from fixtures.synthetic import make_las_text

pytestmark = pytest.mark.integration

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "well_logs"


def _run(script: str, *args: str, cwd: Path):
    return subprocess.run(
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            str(EXAMPLES / script),
            *args,
        ],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=120,
    )


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("01_read_and_inspect.py", "Well 'DEMO-1'"),
        ("02_curves_and_conversion.py", "round trip identical: True"),
        ("03_depth_and_multiwell.py", "common curves : ['GR']"),
        ("05_preprocessing_and_qc.py", "Processing history of the final well"),
    ],
)
def test_example_runs(script, expected, tmp_path):
    result = _run(script, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout
    assert "Traceback" not in result.stderr


def test_example_1_accepts_a_user_file(tmp_path):
    las = tmp_path / "mine.las"
    las.write_text(make_las_text([1.0, 2.0, 3.0], {"GR": [1.0, 2.0, 3.0]}, well="MINE"))
    result = _run("01_read_and_inspect.py", str(las), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Well 'MINE'" in result.stdout


def test_example_4_works_on_a_local_directory_without_downloading(tmp_path):
    d = tmp_path / "las"
    d.mkdir()
    (d / "a.las").write_text(make_las_text([1.0, 2.0], {"GR": [1.0, 2.0]}, well="A"))
    (d / "b.las").write_text(make_las_text([1.0, 2.0], {"GR": [3.0, 4.0]}, well="B"))
    result = _run("04_public_datasets.py", "--dir", str(d), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "common curves: ['GR']" in result.stdout


def test_example_4_reports_missing_directory_instead_of_crashing(tmp_path):
    result = _run(
        "04_public_datasets.py", "--dir", str(tmp_path / "nope"), cwd=tmp_path
    )
    assert result.returncode == 1
    assert "does not exist" in result.stdout
