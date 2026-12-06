"""Tests for scripts/release.py (pure logic and a throwaway git repository)."""

import importlib.util
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "release.py"
spec = importlib.util.spec_from_file_location("release_script", SCRIPT)
assert spec is not None
assert spec.loader is not None
release = importlib.util.module_from_spec(spec)
sys.modules["release_script"] = release
spec.loader.exec_module(release)

pytest.importorskip("packaging")

# ------------------------------------------------------------------- versions


@pytest.mark.parametrize(
    "v", ["0.1.0", "1.0.0", "0.2.0a1", "0.2.0rc2", "1.2.3.post1", "0.1.0.dev0"]
)
def test_valid_versions_pass(v):
    assert release.validate_version(v) == v


@pytest.mark.parametrize("v", ["", "v0.1.0", "0.1.0-rc1", "abc", "0.1.0 ", "01.0.0"])
def test_invalid_or_non_normal_versions_are_rejected(v):
    with pytest.raises(release.ReleaseError):
        release.validate_version(v)


def test_non_normal_form_message_names_the_normal_form():
    with pytest.raises(release.ReleaseError, match=r"0\.1\.0rc1"):
        release.validate_version("0.1.0-rc1")


def test_read_and_set_version(tmp_path):
    f = tmp_path / "_version.py"
    f.write_text('"""doc"""\n\n__version__ = "0.1.0.dev0"\n')
    assert release.read_version(f) == "0.1.0.dev0"
    new = release.set_version_text(f.read_text(), "0.1.0")
    assert '__version__ = "0.1.0"' in new
    assert new.startswith('"""doc"""')  # the rest of the file is untouched
    with pytest.raises(release.ReleaseError):
        release.set_version_text("nothing here", "1.0.0")
    bad = tmp_path / "bad.py"
    bad.write_text("x = 1\n")
    with pytest.raises(release.ReleaseError):
        release.read_version(bad)


def test_real_version_file_is_readable_and_valid():
    assert release.validate_version(release.read_version())


# -------------------------------------------------------------------- citation

CFF = "cff-version: 1.2.0\ntitle: X\nversion: 0.1.0.dev0\nlicense: BSD-3-Clause\n"


def test_citation_version_and_date_added_then_replaced():
    once = release.update_citation_text(CFF, "0.1.0", "2026-12-06")
    assert "version: 0.1.0\n" in once
    assert "date-released: '2026-12-06'" in once
    assert once.count("date-released") == 1
    twice = release.update_citation_text(once, "0.2.0", "2027-01-01")
    assert "version: 0.2.0" in twice
    assert "date-released: '2027-01-01'" in twice
    assert twice.count("date-released") == 1
    assert "license: BSD-3-Clause" in twice  # other fields preserved


def test_citation_without_version_line_is_an_error():
    with pytest.raises(release.ReleaseError, match="no 'version:'"):
        release.update_citation_text("title: X\n", "1.0.0", "2026-01-01")


# ------------------------------------------------------------------- changelog

CHANGELOG = """# Changelog

Intro text.

## [Unreleased]

### Added

- A feature.

## [0.0.1] - 2026-01-01

- Old.
"""


def test_promote_unreleased_creates_a_dated_section_and_a_fresh_unreleased():
    out = release.promote_unreleased(CHANGELOG, "0.1.0", "2026-12-06")
    assert "## [Unreleased]\n\n## [0.1.0] - 2026-12-06\n\n### Added" in out
    assert out.count("## [Unreleased]") == 1
    assert (
        out.index("## [Unreleased]") < out.index("## [0.1.0]") < out.index("## [0.0.1]")
    )
    assert "- A feature." in out  # nothing lost
    assert "- Old." in out
    assert release.changelog_has_version(out, "0.1.0")
    assert not release.changelog_has_version(out, "0.1")


def test_promote_unreleased_errors():
    with pytest.raises(release.ReleaseError, match="already has a section"):
        release.promote_unreleased(CHANGELOG, "0.0.1", "2026-12-06")
    with pytest.raises(release.ReleaseError, match=r"no '## \[Unreleased\]'"):
        release.promote_unreleased(
            "# Changelog\n\n## [0.0.1] - x\n- a\n", "0.1.0", "2026-12-06"
        )
    empty = "# Changelog\n\n## [Unreleased]\n\n## [0.0.1] - 2026-01-01\n- Old.\n"
    with pytest.raises(release.ReleaseError, match="empty"):
        release.promote_unreleased(empty, "0.1.0", "2026-12-06")


def test_real_changelog_has_an_unreleased_section_with_content():
    text = release.CHANGELOG_FILE.read_text(encoding="utf-8")
    assert "## [Unreleased]" in text
    out = release.promote_unreleased(text, "9.9.9", "2099-01-01")
    assert "## [9.9.9] - 2099-01-01" in out


# --------------------------------------------------------------- planned changes


def test_planned_changes_touch_exactly_the_three_files_without_writing():
    before = {
        p: p.read_text(encoding="utf-8")
        for p in (release.VERSION_FILE, release.CITATION_FILE, release.CHANGELOG_FILE)
    }
    changes = release._planned_changes("9.9.9", "2099-01-01")
    assert set(changes) == set(before)
    assert '__version__ = "9.9.9"' in changes[release.VERSION_FILE][1]
    assert "date-released: '2099-01-01'" in changes[release.CITATION_FILE][1]
    assert "## [9.9.9] - 2099-01-01" in changes[release.CHANGELOG_FILE][1]
    assert {
        p: p.read_text(encoding="utf-8") for p in before
    } == before  # nothing written


# --------------------------------------------------------------- desktop launcher


def test_render_and_install_desktop_launcher(tmp_path):
    fake_root = tmp_path / "My GeoMatrix"
    (fake_root / "scripts").mkdir(parents=True)
    (fake_root / "docs" / "assets").mkdir(parents=True)
    (fake_root / "docs" / "assets" / "logo.svg").write_text("<svg/>")

    entry = release.render_desktop_entry(fake_root)
    assert "[Desktop Entry]" in entry
    assert "Name=Publish GeoMatrix" in entry
    assert "Terminal=true" in entry
    assert f'Exec="{(fake_root / "scripts" / "release.sh").resolve()}"' in entry
    assert f"Icon={(fake_root / 'docs' / 'assets' / 'logo.svg').resolve()}" in entry

    apps_dir = tmp_path / "apps"
    written = release.install_desktop_launcher(apps_dir, root=fake_root)
    assert written == apps_dir / "geomatrix-release.desktop"
    assert written.read_text(encoding="utf-8") == entry
    assert written.stat().st_mode & stat.S_IXUSR


# ----------------------------------------------------------------------- misc


def test_sha256(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    assert (
        release.sha256(f)
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_unreachable_pypi_is_reported_as_unknown_not_as_absent(monkeypatch):
    import urllib.error

    def boom(*_a, **_k):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(release.urllib.request, "urlopen", boom)
    assert release.pypi_has_version("geomatrix", "0.1.0") is None
    assert release.pypi_project_exists("geomatrix") is None


def test_pypi_404_means_absent(monkeypatch):
    import urllib.error

    def not_found(*_a, **_k):
        raise urllib.error.HTTPError("u", 404, "nf", None, None)  # type: ignore[arg-type]

    monkeypatch.setattr(release.urllib.request, "urlopen", not_found)
    assert release.pypi_has_version("geomatrix", "0.1.0") is False
    assert release.pypi_project_exists("geomatrix") is False


def test_parser_accepts_documented_commands():
    parser = release.build_parser()
    assert parser.parse_args(["release", "0.1.0", "--dry-run"]).dry_run is True
    assert parser.parse_args(["release", "--yes"]).version is None
    assert parser.parse_args(["check", "--no-smoke", "--any-branch"]).no_smoke is True
    assert parser.parse_args(["testpypi", "--yes"]).yes is True
    assert parser.parse_args(["install-launcher", "--desktop"]).desktop is True
    assert parser.parse_args([]).command is None  # -> interactive menu


def test_release_requires_typed_confirmation():
    assert release.confirm("x", "0.1.0", assume_yes=True)
    import builtins

    original = builtins.input
    try:
        builtins.input = lambda _p="": "nope"
        assert not release.confirm("x", "0.1.0", assume_yes=False)
        builtins.input = lambda _p="": "0.1.0"
        assert release.confirm("x", "0.1.0", assume_yes=False)
    finally:
        builtins.input = original


# ------------------------------------------------------- git, in a scratch repo


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def scratch_repo(tmp_path, monkeypatch):
    remote = tmp_path / "remote.git"
    subprocess.run(
        ["git", "init", "--bare", "-q", "-b", "main", str(remote)], check=True
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    for cmd in (
        ["init", "-q", "-b", "main"],
        ["config", "user.email", "t@example.com"],
        ["config", "user.name", "Tester"],
        ["remote", "add", "origin", str(remote)],
    ):
        _git(repo, *cmd)
    (repo / "README.md").write_text("hi\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    _git(repo, "push", "-q", "origin", "main")
    monkeypatch.setattr(release, "ROOT", repo)
    return repo


def test_preflight_passes_on_a_clean_up_to_date_main(scratch_repo):
    problems, warnings = release.preflight_git(
        branch="main", any_branch=False, remote="origin", version="0.1.0"
    )
    assert problems == []
    assert warnings == []


def test_preflight_flags_dirty_tree_wrong_branch_and_existing_tag(scratch_repo):
    (scratch_repo / "new.txt").write_text("x")
    _git(scratch_repo, "checkout", "-q", "-b", "feature")
    _git(scratch_repo, "tag", "v0.1.0")
    problems, _ = release.preflight_git(
        branch="main", any_branch=False, remote="origin", version="0.1.0"
    )
    text = "\n".join(problems)
    assert "not 'main'" in text
    assert "uncommitted changes" in text
    assert "new.txt" in text
    assert "Tag v0.1.0 already exists locally" in text
    relaxed, _ = release.preflight_git(
        branch="main", any_branch=True, remote="origin", version="0.1.1"
    )
    assert not any("not 'main'" in p for p in relaxed)


def test_preflight_detects_a_tag_that_exists_on_the_remote_and_a_behind_branch(
    scratch_repo, tmp_path
):
    other = tmp_path / "other"
    subprocess.run(
        ["git", "clone", "-q", str(tmp_path / "remote.git"), str(other)], check=True
    )
    for cmd in (
        ["config", "user.email", "t@example.com"],
        ["config", "user.name", "T"],
    ):
        _git(other, *cmd)
    (other / "f.txt").write_text("1")
    _git(other, "add", ".")
    _git(other, "commit", "-q", "-m", "second")
    _git(other, "tag", "v0.2.0")
    _git(other, "push", "-q", "origin", "main", "--tags")
    problems, _ = release.preflight_git(
        branch="main", any_branch=False, remote="origin", version="0.2.0"
    )
    text = "\n".join(problems)
    assert "behind origin/main" in text
    assert "already exists on 'origin'" in text


def test_preflight_missing_remote(scratch_repo):
    problems, _ = release.preflight_git(
        branch="main", any_branch=False, remote="nowhere", version="0.1.0"
    )
    assert any("remote 'nowhere' does not exist" in p for p in problems)
