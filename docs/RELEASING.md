# Releasing

Releases go to PyPI from GitHub Actions (`.github/workflows/release.yml`)
using PyPI Trusted Publishing, so no API token is stored anywhere.

## One-time setup

1. **GitHub.** Create the repository `info-gallary/atlas-firmware` (public,
   empty: no README, licence or .gitignore, since the repo already has them) and push:

   ```bash
   git remote add origin https://github.com/info-gallary/atlas-firmware.git
   git push -u origin main
   ```

2. **GitHub environment.** Repository Settings → Environments → New
   environment named `pypi`. Adding yourself as a required reviewer means
   every upload waits for a click.

3. **PyPI.** Log in at pypi.org → Account settings → Publishing → *Add a new
   pending publisher*:

   | field | value |
   |---|---|
   | PyPI project name | `atlas-firmware` |
   | Owner | `info-gallary` |
   | Repository name | `atlas-firmware` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

   The project is created on PyPI by the first successful upload.

## Each release

1. Set the version in **both** `pyproject.toml` and `atlasfw/__init__.py`.
2. Check locally:

   ```bash
   python -m pytest -q
   python -m build && python -m twine check --strict dist/*
   ```

3. Commit, then tag and push the tag:

   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

The workflow runs the tests, builds the sdist and wheel, checks them, and
uploads them. A PyPI version cannot be re-uploaded once published, even after
deletion. If something is wrong, bump the patch version.

The build backend is pinned below hatchling 1.32. That version writes
`Metadata-Version: 2.5`, which `twine check --strict` (twine 6.2) rejects.
