#!/usr/bin/env python3
"""Release helper for GeoMatrix: check, build, rehearse on TestPyPI, and publish.

Publishing uses PyPI *Trusted Publishing*: this script verifies everything locally,
bumps the version, commits, creates the annotated tag ``vX.Y.Z`` and pushes it. The
GitHub Actions workflow ``.github/workflows/release.yml`` then builds and uploads
the package to PyPI - no password or token is ever stored on your machine.

Usage
-----
::

    python scripts/release.py                    # interactive menu (what a click runs)
    python scripts/release.py check              # run every pre-flight check and build
    python scripts/release.py release 0.1.0 --dry-run
    python scripts/release.py release 0.1.0      # the real thing (asks you to confirm)
    python scripts/release.py testpypi           # rehearsal upload to test.pypi.org
    python scripts/release.py upload             # fallback: upload from this machine
    python scripts/release.py install-launcher   # install a one-click Linux desktop icon

``scripts/release.sh`` is a thin wrapper that uses the project's virtual environment.
Run ``python scripts/release.py --help`` for all options. Standard library only
(plus the ``build``, ``twine`` and ``packaging`` packages from the ``dev`` extra).

A PyPI version can never be re-uploaded or replaced. Read ``docs/publishing.md``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import getpass
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "geomatrix"
VERSION_FILE = ROOT / PACKAGE / "_version.py"
CITATION_FILE = ROOT / "CITATION.cff"
CHANGELOG_FILE = ROOT / "CHANGELOG.md"
DIST_DIR = ROOT / "dist"
DEFAULT_BRANCH = "main"
TESTPYPI_UPLOAD_URL = "https://test.pypi.org/legacy/"


class ReleaseError(Exception):
    """A release step failed; the message tells the user what to do."""


# ------------------------------------------------------------------------ output
def step(message: str) -> None:
    """Print a step heading."""
    print(f"\n==> {message}")


def ok(message: str) -> None:
    """Print a success line."""
    print(f"  [ok]   {message}")


def warn(message: str) -> None:
    """Print a warning line."""
    print(f"  [warn] {message}")


def fail(message: str) -> None:
    """Print a failure line."""
    print(f"  [FAIL] {message}")


def confirm(prompt: str, expected: str, *, assume_yes: bool) -> bool:
    """Ask the user to type *expected* to continue (always true with ``--yes``)."""
    if assume_yes:
        return True
    answer = input(f"{prompt} Type '{expected}' to continue: ").strip()
    return answer == expected


# --------------------------------------------------------------------- subprocess
def run(
    cmd: list[str],
    *,
    check: bool = True,
    capture: bool = False,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command (default: in the project root); raise :class:`ReleaseError` on failure."""
    merged = {**os.environ, **(env or {})}
    proc = subprocess.run(
        cmd, cwd=cwd or ROOT, env=merged, text=True, capture_output=capture, check=False
    )
    if check and proc.returncode != 0:
        detail = (proc.stdout or "") + (proc.stderr or "") if capture else ""
        msg = f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{detail}".rstrip()
        raise ReleaseError(msg)
    return proc


def git(*args: str, check: bool = True) -> str:
    """Run ``git`` and return its stripped standard output."""
    return run(["git", *args], check=check, capture=True).stdout.strip()


def python_module(module: str) -> list[str]:
    """Return the command prefix that runs *module* with the current interpreter."""
    return [sys.executable, "-m", module]


def module_available(module: str) -> bool:
    """Return whether *module* can be imported."""
    return importlib.util.find_spec(module) is not None


# ------------------------------------------------------------ version and text edits
_VERSION_RE = re.compile(r'^(__version__\s*=\s*)"([^"]+)"', re.MULTILINE)


def read_version(path: Path = VERSION_FILE) -> str:
    """Return ``__version__`` from the version file."""
    match = _VERSION_RE.search(path.read_text(encoding="utf-8"))
    if not match:
        msg = f"Could not find __version__ in {path}."
        raise ReleaseError(msg)
    return match.group(2)


def _import_packaging_version() -> tuple[type, type]:
    """Import ``Version`` and ``InvalidVersion`` from ``packaging.version``."""
    try:
        from packaging.version import InvalidVersion, Version
    except ModuleNotFoundError as exc:
        msg = (
            "The 'packaging' library is not installed in this Python environment.\n"
            "Run via './scripts/release.sh' (which uses .venv), or install dev tools with:\n"
            '      pip install -e ".[dev]"'
        )
        raise ReleaseError(msg) from exc
    return Version, InvalidVersion


def validate_version(version: str) -> str:
    """Check that *version* is a valid PEP 440 version and return it normalised.

    Raises
    ------
    ReleaseError
        If the string is not a valid version, or is not in its normal form (for
        example ``v0.1`` or ``0.1.0-rc1``), because PyPI would normalise it and the
        git tag would then disagree with the package version.
    """
    version_cls, invalid_version = _import_packaging_version()

    try:
        parsed = version_cls(version)
    except invalid_version as exc:
        msg = f"{version!r} is not a valid PEP 440 version (try 0.1.0, 0.1.0a1, 0.1.0rc1)."
        raise ReleaseError(msg) from exc
    if str(parsed) != version:
        msg = f"Write the version in normal form: {str(parsed)!r}, not {version!r}."
        raise ReleaseError(msg)
    return version


def set_version_text(text: str, version: str) -> str:
    """Return *text* of the version file with ``__version__`` set to *version*."""
    if not _VERSION_RE.search(text):
        msg = "No __version__ assignment found to update."
        raise ReleaseError(msg)
    return _VERSION_RE.sub(lambda m: f'{m.group(1)}"{version}"', text, count=1)


def update_citation_text(text: str, version: str, date: str) -> str:
    """Return CITATION.cff *text* with ``version`` and ``date-released`` set."""
    if not re.search(r"^version:.*$", text, flags=re.MULTILINE):
        msg = "CITATION.cff has no 'version:' line."
        raise ReleaseError(msg)
    text = re.sub(
        r"^version:.*$", f"version: {version}", text, count=1, flags=re.MULTILINE
    )
    released = f"date-released: '{date}'"
    if re.search(r"^date-released:.*$", text, flags=re.MULTILINE):
        return re.sub(
            r"^date-released:.*$", released, text, count=1, flags=re.MULTILINE
        )
    return re.sub(
        r"^(version:.*)$", rf"\1\n{released}", text, count=1, flags=re.MULTILINE
    )


def changelog_has_version(text: str, version: str) -> bool:
    """Return whether the changelog already has a ``## [version]`` heading."""
    return (
        re.search(rf"^## \[{re.escape(version)}\]", text, flags=re.MULTILINE)
        is not None
    )


def promote_unreleased(text: str, version: str, date: str) -> str:
    """Turn ``## [Unreleased]`` into a dated ``## [version]`` section.

    A fresh, empty ``## [Unreleased]`` heading is kept above it, following the
    *Keep a Changelog* convention.

    Raises
    ------
    ReleaseError
        If there is no ``Unreleased`` section, it is empty, or *version* already
        has a section.
    """
    if changelog_has_version(text, version):
        msg = f"CHANGELOG.md already has a section for {version}."
        raise ReleaseError(msg)
    match = re.search(r"^## \[Unreleased\][ \t]*$", text, flags=re.MULTILINE)
    if not match:
        msg = "CHANGELOG.md has no '## [Unreleased]' section to release."
        raise ReleaseError(msg)
    after = text[match.end() :]
    next_heading = re.search(r"^## \[", after, flags=re.MULTILINE)
    body = after[: next_heading.start()] if next_heading else after
    if not body.strip():
        msg = "The [Unreleased] section of CHANGELOG.md is empty; describe the release first."
        raise ReleaseError(msg)
    return text[: match.start()] + f"## [Unreleased]\n\n## [{version}] - {date}" + after


# ----------------------------------------------------------------------- PyPI queries
def pypi_has_version(
    project: str, version: str, *, host: str = "https://pypi.org"
) -> bool | None:
    """Return whether *project* ``version`` is already on PyPI (``None`` if unreachable)."""
    url = f"{host}/pypi/{project}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            return bool(response.status == 200)
    except urllib.error.HTTPError as exc:
        return False if exc.code == 404 else None
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def pypi_project_exists(project: str) -> bool | None:
    """Return whether the project name is already registered on PyPI."""
    url = f"https://pypi.org/pypi/{project}/json"
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            return bool(json.load(response)["info"]["name"])
    except urllib.error.HTTPError as exc:
        return False if exc.code == 404 else None
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError):
        return None


# ----------------------------------------------------------------------------- git
def preflight_git(
    *, branch: str, any_branch: bool, remote: str, version: str
) -> tuple[list[str], list[str]]:
    """Check the git state. Return ``(problems, warnings)``."""
    problems: list[str] = []
    warnings: list[str] = []
    if not (ROOT / ".git").exists():
        return ["This directory is not a git repository."], warnings

    current = git("branch", "--show-current")
    if not any_branch and current != branch:
        problems.append(
            f"You are on branch '{current}', not '{branch}'. Merge your work into "
            f"'{branch}' first (see docs/publishing.md), or pass --any-branch."
        )
    dirty = run(["git", "status", "--porcelain"], capture=True).stdout.rstrip()
    if dirty:
        problems.append(
            "The working tree has uncommitted changes:\n      "
            + "\n      ".join(dirty.splitlines()[:12])
            + "\n      Commit or stash them first."
        )
    if (
        run(["git", "remote", "get-url", remote], check=False, capture=True).returncode
        != 0
    ):
        problems.append(f"Git remote '{remote}' does not exist.")
        return problems, warnings

    fetched = run(
        ["git", "fetch", remote, "--tags", "--quiet"], check=False, capture=True
    )
    if fetched.returncode != 0:
        warnings.append(
            f"Could not contact '{remote}' ({fetched.stderr.strip() or 'offline?'})."
        )
    else:
        upstream = f"{remote}/{current}"
        if (
            run(
                ["git", "rev-parse", "--verify", "--quiet", upstream],
                check=False,
                capture=True,
            ).returncode
            == 0
        ):
            behind = int(git("rev-list", "--count", f"HEAD..{upstream}"))
            ahead = int(git("rev-list", "--count", f"{upstream}..HEAD"))
            if behind:
                problems.append(
                    f"Your branch is {behind} commit(s) behind {upstream}; pull first."
                )
            if ahead:
                warnings.append(
                    f"{ahead} local commit(s) are not pushed yet; they will be pushed with the tag."
                )
        else:
            warnings.append(
                f"Branch '{current}' has no counterpart on '{remote}' yet; it will be pushed."
            )

    tag = f"v{version}"
    if git("tag", "--list", tag):
        problems.append(f"Tag {tag} already exists locally.")
    remote_tags = run(
        ["git", "ls-remote", "--tags", remote, tag], check=False, capture=True
    )
    if remote_tags.returncode == 0 and remote_tags.stdout.strip():
        problems.append(f"Tag {tag} already exists on '{remote}'.")
    return problems, warnings


# ------------------------------------------------------------------- quality gate
def quality_checks(*, skip_tests: bool, skip_docs: bool) -> None:
    """Run the same gates as CI: format, lint, types, tests, documentation build."""
    missing = [m for m in ("ruff", "mypy", "pytest") if not module_available(m)]
    if missing:
        msg = (
            f"Missing tools: {', '.join(missing)}. Install them with:\n"
            '      pip install -e ".[dev,docs,well,visualization]"'
        )
        raise ReleaseError(msg)
    steps: list[tuple[str, list[str], dict[str, str]]] = [
        ("ruff format --check", [*python_module("ruff"), "format", "--check", "."], {}),
        ("ruff check", [*python_module("ruff"), "check", "."], {}),
        ("mypy", python_module("mypy"), {}),
    ]
    if not skip_tests:
        steps.append(
            (
                "pytest (+ doctests)",
                [
                    *python_module("pytest"),
                    "--doctest-modules",
                    PACKAGE,
                    "tests",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                ],
                {"MPLBACKEND": "Agg"},
            )
        )
    for name, cmd, env in steps:
        print(f"  running {name} ...", flush=True)
        run(cmd, env=env, capture=True)
        ok(name)
    if skip_tests:
        warn("tests skipped (--skip-tests)")
    if skip_docs:
        warn("documentation build skipped (--skip-docs)")
    elif not module_available("mkdocs"):
        warn('mkdocs not installed; docs not built (pip install -e ".[docs]")')
    else:
        print("  running mkdocs build --strict ...", flush=True)
        run(
            [*python_module("mkdocs"), "build", "--strict", "--quiet"],
            env={"NO_MKDOCS_2_WARNING": "1"},
            capture=True,
        )
        ok("mkdocs build --strict")


# --------------------------------------------------------------------------- build
def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_distributions(version: str) -> list[Path]:
    """Build the sdist and wheel into a clean ``dist/`` and validate them.

    Raises
    ------
    ReleaseError
        If the build fails, ``twine check`` rejects the files, or the artifact
        names do not carry *version*.
    """
    for tool in ("build", "twine"):
        if not module_available(tool):
            msg = f'The "{tool}" package is missing: pip install -e ".[dev]"'
            raise ReleaseError(msg)
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    print(
        "  building sdist and wheel (needs network for the build backend) ...",
        flush=True,
    )
    run([*python_module("build"), "--outdir", str(DIST_DIR)], capture=True)
    files = sorted(DIST_DIR.glob("*"))
    wheels = [f for f in files if f.suffix == ".whl"]
    sdists = [f for f in files if f.name.endswith(".tar.gz")]
    if len(wheels) != 1 or len(sdists) != 1:
        msg = f"Expected one wheel and one sdist in dist/, found: {[f.name for f in files]}"
        raise ReleaseError(msg)
    for f in files:
        if f"-{version}" not in f.name:
            msg = f"{f.name} does not contain version {version}; is _version.py up to date?"
            raise ReleaseError(msg)
    run([*python_module("twine"), "check", *map(str, files)], capture=True)
    ok("twine check passed")
    for f in files:
        ok(f"{f.name}  ({f.stat().st_size / 1024:.0f} KiB)  sha256 {sha256(f)[:16]}...")
    return files


def smoke_test(wheel: Path, version: str) -> None:
    """Install the wheel into a throwaway virtual environment and import it."""
    import venv

    with tempfile.TemporaryDirectory(prefix="geomatrix-smoke-") as tmp:
        env_dir = Path(tmp) / "venv"
        venv.EnvBuilder(with_pip=True).create(env_dir)
        bindir = "Scripts" if os.name == "nt" else "bin"
        python = str(env_dir / bindir / ("python.exe" if os.name == "nt" else "python"))
        print(
            "  installing the wheel into a clean environment (needs network) ...",
            flush=True,
        )
        run([python, "-m", "pip", "install", "--quiet", str(wheel)], capture=True)
        probe = (
            f"import {PACKAGE}, sys; assert {PACKAGE}.__version__ == {version!r}, {PACKAGE}.__version__; "
            "import geomatrix.well, geomatrix.io; "
            "bad = [m for m in ('matplotlib','plotly','lasio') if m in sys.modules]; "
            "assert not bad, f'optional libs imported by default: {bad}'; "
            f"print({PACKAGE}.__version__)"
        )
        out = run([python, "-c", probe], capture=True).stdout.strip()
        run([python, "-m", "pip", "check"], capture=True)
        ok(
            f"clean install imports as version {out}; no optional library loaded by default"
        )


# ------------------------------------------------------------ Linux desktop launcher
def _desktop_exec_quote(value: str) -> str:
    """Quote an ``Exec=`` token per the freedesktop Desktop Entry Specification."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("`", "\\`")
        .replace("$", "\\$")
        .replace("%", "%%")
    )
    if any(ch in value for ch in " \t\n\"'\\><~|&;$*?#()`"):
        return f'"{escaped}"'
    return escaped


def render_desktop_entry(root: Path = ROOT) -> str:
    """Return a freedesktop ``.desktop`` entry pointing at *root*/scripts/release.sh."""
    launcher = (root / "scripts" / "release.sh").resolve()
    icon = (root / "docs" / "assets" / "logo.svg").resolve()
    lines = [
        "[Desktop Entry]",
        "Version=1.0",
        "Type=Application",
        "Name=Publish GeoMatrix",
        "Comment=Check, build, rehearse on TestPyPI, or publish GeoMatrix to PyPI",
        f"Path={root.resolve()}",
        f"Exec={_desktop_exec_quote(str(launcher))}",
        "Terminal=true",
        "Categories=Development;",
    ]
    if icon.exists():
        lines.append(f"Icon={icon}")
    return "\n".join(lines) + "\n"


def install_desktop_launcher(
    target_dir: Path,
    *,
    filename: str = "geomatrix-release.desktop",
    root: Path = ROOT,
) -> Path:
    """Write an executable ``.desktop`` file into *target_dir* and return its path."""
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / filename
    dest.write_text(render_desktop_entry(root), encoding="utf-8")
    mode = dest.stat().st_mode
    dest.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return dest


# ------------------------------------------------------------------------- commands
def _planned_changes(version: str, date: str) -> dict[Path, tuple[str, str]]:
    """Return ``{file: (old text, new text)}`` for a release of *version*."""
    version_text = VERSION_FILE.read_text(encoding="utf-8")
    citation_text = CITATION_FILE.read_text(encoding="utf-8")
    changelog_text = CHANGELOG_FILE.read_text(encoding="utf-8")
    changes: dict[Path, tuple[str, str]] = {
        VERSION_FILE: (version_text, set_version_text(version_text, version)),
        CITATION_FILE: (
            citation_text,
            update_citation_text(citation_text, version, date),
        ),
    }
    if changelog_has_version(changelog_text, version):
        changes[CHANGELOG_FILE] = (changelog_text, changelog_text)
    else:
        changes[CHANGELOG_FILE] = (
            changelog_text,
            promote_unreleased(changelog_text, version, date),
        )
    return changes


def _show_diff(changes: dict[Path, tuple[str, str]]) -> None:
    for path, (old, new) in changes.items():
        if old == new:
            print(f"  {path.relative_to(ROOT)}: unchanged")
            continue
        diff = difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            f"a/{path.name}",
            f"b/{path.name}",
            lineterm="",
            n=1,
        )
        print("\n".join("    " + line for line in diff))


def cmd_check(args: argparse.Namespace) -> int:
    """Run all pre-flight checks and build the distributions (no release)."""
    version = read_version()
    step(f"Pre-flight checks for {PACKAGE} {version}")
    validate_version(version)
    ok(f"version {version} is valid")
    problems, warnings = preflight_git(
        branch=args.branch,
        any_branch=args.any_branch,
        remote=args.remote,
        version=version,
    )
    for w in warnings:
        warn(w)
    for p in problems:
        fail(p)
    published = pypi_has_version(PACKAGE, version)
    if published is True:
        problems.append(
            f"{PACKAGE} {version} is already on PyPI; versions cannot be re-used."
        )
        fail(problems[-1])
    elif published is None:
        warn("Could not reach pypi.org to check whether this version exists.")
    else:
        ok(f"{PACKAGE} {version} is not on PyPI yet")
    step("Quality gate (same as CI)")
    quality_checks(skip_tests=args.skip_tests, skip_docs=args.skip_docs)
    step("Build and validate distributions")
    files = build_distributions(version)
    if not args.no_smoke:
        step("Smoke test of the built wheel")
        smoke_test(next(f for f in files if f.suffix == ".whl"), version)
    print()
    if problems:
        print(
            f"Checks finished with {len(problems)} blocking problem(s) (listed above)."
        )
        return 1
    print("All checks passed. The package is ready to release.")
    return 0


def cmd_build(_args: argparse.Namespace) -> int:
    """Build and validate the distributions only."""
    version = read_version()
    step(f"Building {PACKAGE} {version}")
    build_distributions(version)
    return 0


def _upload(
    repository_url: str | None, token_env: str, label: str, *, assume_yes: bool
) -> int:
    version = read_version()
    if not DIST_DIR.exists() or not list(DIST_DIR.glob("*")):
        msg = "dist/ is empty: run 'python scripts/release.py build' first."
        raise ReleaseError(msg)
    files = sorted(DIST_DIR.glob("*"))
    if any(f"-{version}" not in f.name for f in files):
        msg = f"dist/ does not match version {version}; rebuild it."
        raise ReleaseError(msg)
    step(f"Upload {PACKAGE} {version} to {label}")
    for f in files:
        print(f"    {f.name}")
    if not confirm(
        "This upload cannot be undone or overwritten.", version, assume_yes=assume_yes
    ):
        print("Cancelled.")
        return 1
    token = os.environ.get(token_env) or getpass.getpass(
        f"{label} API token (input hidden, from {token_env}): "
    )
    if not token.startswith("pypi-"):
        msg = "That does not look like a PyPI API token (they start with 'pypi-')."
        raise ReleaseError(msg)
    env = {"TWINE_USERNAME": "__token__", "TWINE_PASSWORD": token}
    cmd = [*python_module("twine"), "upload", "--non-interactive"]
    if repository_url:
        cmd += ["--repository-url", repository_url]
    run([*cmd, *map(str, files)], env=env)
    return 0


def cmd_testpypi(args: argparse.Namespace) -> int:
    """Upload ``dist/`` to TestPyPI as a rehearsal."""
    code = _upload(
        TESTPYPI_UPLOAD_URL, "TESTPYPI_TOKEN", "TestPyPI", assume_yes=args.yes
    )
    if code == 0:
        print(
            "\nTest the install (dependencies come from the real PyPI):\n"
            f"  pip install --index-url https://test.pypi.org/simple/ "
            f"--extra-index-url https://pypi.org/simple/ {PACKAGE}=={read_version()}"
        )
    return code


def cmd_upload(args: argparse.Namespace) -> int:
    """Fallback: upload ``dist/`` straight to PyPI with an API token."""
    published = pypi_has_version(PACKAGE, read_version())
    if published is True:
        msg = f"{PACKAGE} {read_version()} is already on PyPI."
        raise ReleaseError(msg)
    return _upload(None, "PYPI_TOKEN", "PyPI", assume_yes=args.yes)


def cmd_install_launcher(args: argparse.Namespace) -> int:
    """Install a clickable Linux ``.desktop`` launcher pointing to this checkout."""
    step("Installing Linux desktop launcher")
    app_dir = (
        Path(args.dir)
        if args.dir
        else Path.home() / ".local" / "share" / "applications"
    )
    installed = install_desktop_launcher(app_dir)
    ok(f"installed application menu launcher: {installed}")
    if args.desktop:
        desktop_dir = Path.home() / "Desktop"
        if desktop_dir.is_dir():
            desk_file = install_desktop_launcher(
                desktop_dir, filename="GeoMatrix-Release.desktop"
            )
            ok(f"installed Desktop icon: {desk_file}")
            print(
                "  Note (Ubuntu/GNOME): right-click the Desktop icon once and select 'Allow Launching'."
            )
        else:
            warn(f"Desktop folder not found at {desktop_dir}; skipped --desktop.")
    print(
        "\nYou can now open 'Publish GeoMatrix' from your Applications menu (or Desktop icon)."
    )
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    """Verify, bump the version, commit, tag and push (the workflow publishes)."""
    current = read_version()
    version = validate_version(args.version) if args.version else current
    today = dt.date.today().isoformat()
    version_cls, _ = _import_packaging_version()

    step(
        f"Release plan: {PACKAGE} {current} -> {version}"
        + ("   [DRY RUN]" if args.dry_run else "")
    )
    if version_cls(version).is_prerelease or version_cls(version).is_devrelease:
        warn("Pre-release: users must run 'pip install --pre geomatrix' to get it.")

    problems, warnings = preflight_git(
        branch=args.branch,
        any_branch=args.any_branch,
        remote=args.remote,
        version=version,
    )
    published = pypi_has_version(PACKAGE, version)
    if published is True:
        problems.append(
            f"{PACKAGE} {version} is already on PyPI; choose a new version."
        )
    elif published is None:
        warnings.append(
            "Could not reach pypi.org to check whether this version exists."
        )
    for w in warnings:
        warn(w)
    if problems:
        for p in problems:
            fail(p)
        if not args.dry_run:
            print("\nNothing was changed. Fix the problems above and run again.")
            return 1
        warn("In a real run these problems would stop the release here.")

    step("Files that will change")
    changes = _planned_changes(version, today)
    _show_diff(changes)

    if args.dry_run:
        print(
            "\nDRY RUN: nothing was modified, committed, tagged or pushed.\n"
            "A real run would now: write the files above, run the quality gate and the "
            f"build, commit 'Release v{version}', tag v{version}, and push the branch and the tag.\n"
            "(Run 'python scripts/release.py check' to execute the checks and build.)"
        )
        return 1 if problems else 0

    if not confirm(
        f"About to release {PACKAGE} {version} (tag v{version}, pushed to '{args.remote}'). "
        "Publishing to PyPI cannot be undone.",
        version,
        assume_yes=args.yes,
    ):
        print("Cancelled; nothing was changed.")
        return 1

    originals = {p: old for p, (old, _new) in changes.items()}
    try:
        for path, (_old, new) in changes.items():
            path.write_text(new, encoding="utf-8")
        step("Quality gate (same as CI)")
        quality_checks(skip_tests=args.skip_tests, skip_docs=args.skip_docs)
        step("Build and validate distributions")
        files = build_distributions(version)
        if not args.no_smoke:
            step("Smoke test of the built wheel")
            smoke_test(next(f for f in files if f.suffix == ".whl"), version)
    except (ReleaseError, KeyboardInterrupt):
        for path, old in originals.items():  # leave the tree exactly as we found it
            path.write_text(old, encoding="utf-8")
        print(
            "\nA check failed: the version/changelog edits were rolled back. Nothing was committed or pushed."
        )
        raise

    step("Commit, tag and push")
    git("add", *[str(p.relative_to(ROOT)) for p in changes])
    if git("diff", "--cached", "--name-only"):
        git("commit", "-m", f"Release v{version}")
        ok(f"committed 'Release v{version}'")
    else:
        ok("version files were already up to date; no commit needed")
    git("tag", "-a", f"v{version}", "-m", f"{PACKAGE} {version}")
    ok(f"tagged v{version}")
    run(["git", "push", args.remote, "HEAD"])
    run(["git", "push", args.remote, f"v{version}"])
    ok(f"pushed branch and tag v{version} to '{args.remote}'")

    repo = git("remote", "get-url", args.remote).removesuffix(".git")
    print(
        f"\nDone. The GitHub Actions workflow is now publishing {PACKAGE} {version}.\n"
        f"  Watch it : {repo}/actions\n"
        f"  PyPI page: https://pypi.org/project/{PACKAGE}/{version}/ (appears after the workflow succeeds)\n"
        f"  Verify   : pip install {PACKAGE}=={version}"
    )
    return 0


# ------------------------------------------------------------------- menu and CLI
def interactive_menu(parser: argparse.ArgumentParser) -> int:
    """Show a small menu (used when the script is started without arguments)."""
    print(f"GeoMatrix release helper  (current version: {read_version()})\n")
    print("  1) Check everything and build        (safe, changes nothing)")
    print("  2) Dry-run a release                 (safe, shows the plan)")
    print("  3) Rehearse on TestPyPI              (needs a TestPyPI token)")
    print("  4) RELEASE to PyPI                   (bumps version, tags, pushes)")
    print("  5) Install one-click Linux launcher  (Applications menu + Desktop)")
    print("  q) Quit")
    choice = input("\nChoose: ").strip().lower()
    if choice == "1":
        return main(["check"])
    if choice == "2":
        v = input("Version to release (Enter = current): ").strip()
        return main(["release", *([v] if v else []), "--dry-run"])
    if choice == "3":
        return main(["build"]) or main(["testpypi"])
    if choice == "4":
        v = input("Version to release (Enter = current): ").strip()
        return main(["release", *([v] if v else [])])
    if choice == "5":
        return main(["install-launcher", "--desktop"])
    if choice != "q":
        parser.print_help()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="release.py",
        description="Check, build and publish GeoMatrix to PyPI (see docs/publishing.md).",
    )
    sub = parser.add_subparsers(dest="command")

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--branch",
            default=DEFAULT_BRANCH,
            help=f"branch releases are made from (default: {DEFAULT_BRANCH})",
        )
        p.add_argument(
            "--any-branch",
            action="store_true",
            help="allow releasing from any branch",
        )
        p.add_argument(
            "--remote",
            default="origin",
            help="git remote to push to (default: origin)",
        )
        p.add_argument(
            "--skip-tests",
            action="store_true",
            help="skip pytest (not recommended)",
        )
        p.add_argument(
            "--skip-docs",
            action="store_true",
            help="skip the documentation build",
        )
        p.add_argument(
            "--no-smoke",
            action="store_true",
            help="skip the clean-install smoke test (it needs network)",
        )

    check = sub.add_parser(
        "check", help="run all pre-flight checks and build (changes nothing)"
    )
    common(check)
    check.set_defaults(func=cmd_check)

    sub.add_parser("build", help="build and validate dist/ only").set_defaults(
        func=cmd_build
    )

    for name, func, text in (
        ("testpypi", cmd_testpypi, "upload dist/ to TestPyPI (rehearsal)"),
        (
            "upload",
            cmd_upload,
            "fallback: upload dist/ to PyPI from this machine with a token",
        ),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
        p.set_defaults(func=func)

    launcher = sub.add_parser(
        "install-launcher",
        help="create a clickable Linux .desktop launcher for this repository",
    )
    launcher.add_argument(
        "--desktop",
        action="store_true",
        help="also place a clickable GeoMatrix-Release.desktop icon on ~/Desktop",
    )
    launcher.add_argument(
        "--dir",
        help="override the target applications directory (default: ~/.local/share/applications)",
    )
    launcher.set_defaults(func=cmd_install_launcher)

    release = sub.add_parser(
        "release",
        help="bump version, commit, tag and push (the workflow publishes)",
    )
    release.add_argument(
        "version",
        nargs="?",
        help="new version, e.g. 0.1.0 (default: the current one)",
    )
    release.add_argument(
        "--dry-run", action="store_true", help="show the plan; change nothing"
    )
    release.add_argument(
        "--yes", action="store_true", help="do not ask for confirmation"
    )
    common(release)
    release.set_defaults(func=cmd_release)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if not getattr(args, "command", None):
            return interactive_menu(parser)
        return int(args.func(args))
    except ReleaseError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
