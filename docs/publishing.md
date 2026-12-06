# Publishing GeoMatrix to PyPI

GeoMatrix publishes to the Python Package Index (PyPI) using **PyPI Trusted Publishing**
(OpenID Connect) via `.github/workflows/release.yml`, driven locally by the release
helper in `scripts/release.sh` (`scripts/release.py`).

You do **not** need to store long-lived PyPI passwords or API tokens on your computer.
Once the one-time setup below is complete, every release is a **single command** or a
**single click**.

!!! warning "PyPI versions are permanent"
    Once a version (for example `0.1.0`) is uploaded to PyPI, it can **never** be
    overwritten or re-uploaded—even if you delete it from PyPI. If you discover a
    mistake after publishing, fix it and publish the next version (such as `0.1.1`).
    The same immutability rule applies to TestPyPI.

---

## 1. One-time setup (do this once)

Complete these four steps before your very first release. You will not need to repeat
them for subsequent releases.

### 1.1 Create a PyPI account (and optionally TestPyPI)

1. Register at <https://pypi.org/account/register/> and verify your email address.
2. Enable **two-factor authentication (2FA)** in your PyPI account settings (PyPI
   requires 2FA for all maintainers).
3. *(Recommended)* Also create an account at <https://test.pypi.org/account/register/>
   if you want to rehearse your first upload on TestPyPI. TestPyPI is completely
   separate from PyPI and has its own accounts and tokens.

### 1.2 Register GeoMatrix as a Trusted Publisher on PyPI

Because `geomatrix` has not been published yet, register a **Pending Publisher** on
PyPI:

1. Open <https://pypi.org/manage/account/publishing/>.
2. Scroll to **Add a new pending publisher** and enter these exact values:

| Field | Exact value |
| --- | --- |
| **PyPI Project Name** | `geomatrix` |
| **Owner** | `Ashraf-ISM` |
| **Repository name** | `GeoMatrix` |
| **Workflow name** | `release.yml` |
| **Environment name** | `pypi` |

3. Click **Add**.

When the first GitHub Actions release runs, PyPI automatically creates the `geomatrix`
project and converts this pending publisher into a permanent trusted publisher.

### 1.3 Create the `pypi` environment in GitHub

The release workflow deploys to a GitHub Actions environment named `pypi`:

1. Open <https://github.com/Ashraf-ISM/GeoMatrix/settings/environments>.
2. Click **New environment**, name it exactly **`pypi`**, and click
   **Configure environment**.
3. *(Recommended)* Check **Required reviewers** and add your GitHub username. GitHub
   Actions will then pause right before uploading and ask you for one final click to
   approve the publish.
4. *(Optional)* Under **Deployment branches and tags**, restrict deployments to tags
   matching `v*`.

### 1.4 Review package metadata before `0.1.0`

Before cutting the first public release, double-check:

- `pyproject.toml`: update `authors` (currently `"GeoMatrix developers"`) and
  `classifiers` (e.g. `Development Status :: 2 - Pre-Alpha` → `3 - Alpha` when ready).
- `CITATION.cff`: replace `"GeoMatrix developers"` with named author(s) and ORCID(s)
  if desired. (`version` and `date-released` are updated automatically by the script.)
- `CHANGELOG.md`: verify that `## [Unreleased]` lists every user-visible change for
  the release.
- `README.md`: this file becomes the PyPI project description; verify its links and
  examples look clean.

Make sure your local virtual environment has the release tools installed and the
wrapper script is executable:

```bash
source .venv/bin/activate
pip install -e ".[dev,docs,well,visualization]"
chmod +x scripts/release.sh scripts/release.py
```

---

## 2. Prepare the `main` branch

Releases are tagged from `main` by default so that documentation and changelog links
on GitHub match the published package. If your recent work is on `Well-log`, commit
and push it, then merge `Well-log` into `main`:

```bash
# 1. Inspect working tree and commit remaining work on Well-log
git status
git add -A
git commit -m "Complete Phase 3 visualisation and PyPI release tooling"
git push origin Well-log

# 2. Switch to main, merge Well-log, and push main
git switch main
git pull origin main
git merge Well-log
git push origin main
```

!!! note "Releasing from another branch"
    If you intentionally want to release from a branch other than `main`, pass
    `--branch Well-log` (or `--any-branch`) to `./scripts/release.sh`.

---

## 3. Publish step by step (every release)

### Step 1 — Run pre-flight checks and local build (safe, changes nothing)

```bash
./scripts/release.sh check
```

This verifies:

1. `geomatrix/_version.py` is a valid, normalised PEP 440 version.
2. Git is on `main`, has no uncommitted changes, is up to date with `origin`, and the
   target tag does not already exist locally or on `origin`.
3. The version does not already exist on PyPI.
4. Full CI quality gate: `ruff format --check .`, `ruff check .`, `mypy`,
   `pytest --doctest-modules geomatrix tests`, and `mkdocs build --strict`.
5. Clean distribution build (`python -m build`) producing one wheel (`.whl`) and one
   source tarball (`.tar.gz`) in `dist/`, validated with `twine check`.
6. Clean-environment smoke test: installs the built wheel into a temporary virtual
   environment, verifies `geomatrix.__version__`, checks `pip check`, and confirms
   optional libraries (`matplotlib`, `plotly`, `lasio`) are **not** imported by default.

### Step 2 — Dry-run the release (safe, changes nothing)

```bash
./scripts/release.sh release 0.1.0 --dry-run
```

This prints the exact diffs that would be applied to `geomatrix/_version.py`,
`CITATION.cff`, and `CHANGELOG.md` without modifying any file, creating any commit, or
pushing anything.

### Step 3 — *(Optional, recommended for your first release)* Rehearse on TestPyPI

1. Create an API token at <https://test.pypi.org/manage/account/token/> (starts with
   `pypi-`).
2. Build and upload the current dev version (for example `0.1.0.dev0`) to TestPyPI:

```bash
./scripts/release.sh build
./scripts/release.sh testpypi
```

You can paste the token at the hidden prompt, or pass it via the environment variable
`TESTPYPI_TOKEN` (never commit tokens to git). If you rehearse more than once, bump
`0.1.0.dev0` → `0.1.0.dev1` so TestPyPI sees a new version.

3. Test installing the rehearsal package in a clean virtual environment (pulling
   dependencies such as NumPy/SciPy/pandas from real PyPI):

```bash
python3 -m venv /tmp/test-geomatrix
/tmp/test-geomatrix/bin/pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  geomatrix==0.1.0.dev0
/tmp/test-geomatrix/bin/python -c "import geomatrix; print(geomatrix.__version__)"
rm -rf /tmp/test-geomatrix
```

### Step 4 — Publish to PyPI in one command

```bash
./scripts/release.sh release 0.1.0
```

What this single command does automatically:

1. Runs git and PyPI pre-flight checks.
2. Shows the exact diff for `geomatrix/_version.py`, `CITATION.cff`, and `CHANGELOG.md`.
3. Asks you to type `0.1.0` to confirm.
4. Writes the three version/release files, runs the full CI quality gate, builds `dist/`,
   runs `twine check`, and smoke-tests the wheel in a fresh virtual environment.
   - **Automatic rollback:** if *any* check or build step fails, all file edits are
     automatically restored and nothing is committed, tagged, or pushed.
5. Commits `Release v0.1.0`, creates annotated tag `v0.1.0`, and pushes both the branch
   and tag to `origin`.
6. GitHub Actions automatically triggers `.github/workflows/release.yml`, builds fresh
   distributions, and publishes `geomatrix 0.1.0` to PyPI.

!!! tip "Pre-releases (alpha / beta / release candidate)"
    To publish a test release on real PyPI without making it the default for `pip install geomatrix`,
    use a PEP 440 pre-release version such as `0.1.0a1` or `0.1.0rc1`:

    ```bash
    ./scripts/release.sh release 0.1.0rc1
    ```

    Users opt in with `pip install --pre geomatrix`.

---

## 4. Publish in one click (Linux desktop)

### Option A — Install a clickable Applications / Desktop icon (Ubuntu & Linux)

Run this **once** from the repository root:

```bash
./scripts/release.sh install-launcher --desktop
```

This generates a freedesktop launcher pointing to your current checkout (no hardcoded
paths are committed to git):

- `~/.local/share/applications/geomatrix-release.desktop` (appears as **Publish GeoMatrix**
  in your Applications menu)
- `~/Desktop/GeoMatrix-Release.desktop` (clickable Desktop icon)

On Ubuntu (GNOME), right-click `GeoMatrix-Release.desktop` on your Desktop **once** and
choose **Allow Launching**.

From then on, clicking **Publish GeoMatrix** opens a terminal with the interactive menu:

```text
GeoMatrix release helper  (current version: 0.1.0.dev0)

  1) Check everything and build        (safe, changes nothing)
  2) Dry-run a release                 (safe, shows the plan)
  3) Rehearse on TestPyPI              (needs a TestPyPI token)
  4) RELEASE to PyPI                   (bumps version, tags, pushes)
  5) Install one-click Linux launcher  (Applications menu + Desktop)
  q) Quit
```

The window stays open after completion so you can inspect the output before pressing
Enter to close.

### Option B — Launch from terminal or Ubuntu Files

- In a terminal: run `./scripts/release.sh` with no arguments to open the same menu.
- In Ubuntu Files: right-click `scripts/release.sh` and select **Run as a Program**.

---

## 5. Post-release verification & next development cycle

1. **Watch GitHub Actions:** open <https://github.com/Ashraf-ISM/GeoMatrix/actions> and
   wait for **Publish GeoMatrix to PyPI** to finish. If you enabled Required Reviewers
   on the `pypi` environment, click **Review deployments → Approve and deploy**.
2. **Inspect the live PyPI page:** <https://pypi.org/project/geomatrix/0.1.0/>.
3. **Verify a fresh end-user install:**

```bash
python3 -m venv /tmp/verify-geomatrix
/tmp/verify-geomatrix/bin/pip install "geomatrix[well,visualization]==0.1.0"
/tmp/verify-geomatrix/bin/python -c "import geomatrix; print(geomatrix.__version__)"
rm -rf /tmp/verify-geomatrix
```

4. *(Optional)* Create a GitHub Release on tag `v0.1.0` copying the notes from
   `CHANGELOG.md`.
5. **Start the next development version** before adding new commits, so development
   builds never collide with `0.1.0`:
   - Set `__version__ = "0.2.0.dev0"` in `geomatrix/_version.py` (and
     `version: 0.2.0.dev0` in `CITATION.cff`).
   - Commit `Start 0.2.0.dev0 development` and push.

---

## 6. Fallback: upload directly from your machine (API token)

Prefer Trusted Publishing (Section 3) for normal releases. If GitHub Actions is
unavailable and you must upload manually from your computer:

1. Create a PyPI API token at <https://pypi.org/manage/account/token/>.
2. Build and upload:

```bash
./scripts/release.sh build
./scripts/release.sh upload
```

`release.sh upload` reads `PYPI_TOKEN` from the environment if set, or prompts with
hidden input (`getpass`) so the token is never echoed or passed on the command line.
Never commit API tokens to the repository.

---

## 7. Script command reference

| Command | Effect | Modifies repo / PyPI? |
| --- | --- | --- |
| `./scripts/release.sh` | Open interactive menu | Depends on choice |
| `./scripts/release.sh check` | Git + PyPI checks, CI gate, build, wheel smoke test | Writes `dist/` only (gitignored) |
| `./scripts/release.sh build` | Build sdist + wheel into `dist/` and run `twine check` | Writes `dist/` only |
| `./scripts/release.sh release 0.1.0 --dry-run` | Preview version, `CITATION.cff`, and `CHANGELOG.md` diffs | No |
| `./scripts/release.sh release 0.1.0` | Check, bump, build, smoke-test, commit, tag `v0.1.0`, push | Yes (triggers PyPI workflow) |
| `./scripts/release.sh testpypi` | Upload `dist/` to TestPyPI | Uploads to TestPyPI |
| `./scripts/release.sh upload` | Fallback direct upload of `dist/` to PyPI with token | Uploads to PyPI |
| `./scripts/release.sh install-launcher --desktop` | Create clickable Linux `.desktop` launcher | Writes `~/.local/...` and `~/Desktop/` |

Useful flags for `check` and `release`:

- `--branch <name>` — require a specific release branch (default: `main`).
- `--any-branch` — allow running on the current branch without switching to `main`.
- `--no-smoke` — skip the clean-venv wheel install test (useful offline).
- `--skip-docs` — skip `mkdocs build --strict`.
- `--yes` — skip typed confirmation prompts (for automation).

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| GitHub Actions `403` / `invalid-publisher` | Pending Publisher fields on PyPI do not match `release.yml` | Verify Owner (`Ashraf-ISM`), Repo (`GeoMatrix`), Workflow (`release.yml`), and Environment (`pypi`) match exactly |
| Workflow stops waiting on `publish` job | `pypi` environment has Required Reviewers enabled | Open the workflow run on GitHub Actions and click **Approve and deploy** |
| `400 File already exists` on PyPI or TestPyPI | That exact version was already uploaded | Choose a new version (e.g. `0.1.1` or `0.1.0.dev1`); PyPI never overwrites existing versions |
| `The working tree has uncommitted changes` | Uncommitted edits or untracked files in git | Run `git status`, commit or stash your changes, then retry |
| `You are on branch 'Well-log', not 'main'` | Default release branch is `main` | Merge `Well-log` into `main` (Section 2), or pass `--branch Well-log` |
| `twine check` fails on `README.md` | Invalid Markdown / image links or metadata field | Fix the reported line in `README.md` or `pyproject.toml`, then re-run `./scripts/release.sh build` |
| Clean-venv smoke test fails offline | `pip` needs network to install core deps (`numpy`, `scipy`, `pandas`) | Reconnect to the internet, or pass `--no-smoke` for an offline check |
