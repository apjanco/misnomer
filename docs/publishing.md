# Publishing misnomer to PyPI

misnomer is not on PyPI yet. The name `misnomer` was unclaimed as of
2026-12-11 (`https://pypi.org/pypi/misnomer/json` returned 404); the first
successful upload claims it. Packaging is already set up: `uv build` produces
a clean sdist and wheel from `pyproject.toml` (build backend `uv_build`), and
both include `src/misnomer/data/`.

## Before the first release

1. **Pick a license** and add it in two places: a `LICENSE` file at the repo
   root, and `license = "<SPDX id>"` plus `license-files = ["LICENSE"]` under
   `[project]` in `pyproject.toml`. PyPI and most users treat a package with
   no license as all rights reserved.
2. **Check the metadata** in `pyproject.toml`: `version`, `description`,
   `authors`, `requires-python`, and `[project.urls]`. Consider adding
   `classifiers` and `keywords` for search.
3. **Fix the README logo for PyPI.** PyPI renders `README.md` as the project
   page but cannot resolve relative image paths (`logo-light.png`). Use
   absolute URLs, e.g.
   `https://raw.githubusercontent.com/apjanco/misnomer/main/logo-light.png`.
4. **Run the checks:** `uv sync --all-extras --group dev && uv run pytest -q`.

## Test on TestPyPI first

TestPyPI is a separate sandbox index with its own account
(https://test.pypi.org/account/register/).

```bash
rm -rf dist && uv build
# create an API token at https://test.pypi.org/manage/account/token/
uv publish --publish-url https://test.upload.pypi.org/legacy/ --token <testpypi-token>

# install it in a throwaway environment; dependencies come from real PyPI
uv run --isolated --no-project \
  --index https://test.pypi.org/simple/ --index-strategy unsafe-best-match \
  --with "misnomer[model]" -- misnomer version
```

## Publish to PyPI

### Option A: manually, with an API token (simplest for the first release)

1. Create an account at https://pypi.org/account/register/ and turn on 2FA (required).
2. Create an API token at https://pypi.org/manage/account/token/. For the
   very first upload it must be account-scoped; after the project exists,
   replace it with a token scoped to `misnomer` only.
3. Build and upload:

   ```bash
   rm -rf dist && uv build
   uv publish --token <pypi-token>      # or: export UV_PUBLISH_TOKEN=<pypi-token>
   ```

4. Check: `uv run --isolated --no-project --with misnomer -- misnomer version`.

### Option B: from GitHub Actions with Trusted Publishing (recommended going forward)

This publishes on every GitHub release with no long-lived token stored anywhere.

1. On PyPI, go to *Your projects → Publishing* (or, before the first release,
   https://pypi.org/manage/account/publishing/ to add a *pending* publisher)
   and add a GitHub publisher: owner `apjanco`, repository `misnomer`,
   workflow `publish.yml`, environment `pypi`.
2. In the GitHub repo, create an environment named `pypi`
   (*Settings → Environments*); optionally require a reviewer.
3. Add `.github/workflows/publish.yml`:

   ```yaml
   name: Publish to PyPI
   on:
     release:
       types: [published]
   jobs:
     publish:
       runs-on: ubuntu-latest
       environment: pypi
       permissions:
         id-token: write   # required for trusted publishing
         contents: read
       steps:
         - uses: actions/checkout@v4
         - uses: astral-sh/setup-uv@v6
         - run: uv build
         - run: uv publish   # picks up the OIDC credential automatically
   ```

4. Release: bump `version` in `pyproject.toml` (or `uv version --bump minor`),
   commit, then create a GitHub release with tag `v<version>`.

## Every release

- Versions on PyPI are immutable: a version number can be uploaded once,
  ever, even if you delete it. Bump `version` for every upload.
- The package version (`pyproject.toml`) and the scorer version
  (`scorer_version` in `ScorerConfig`, see the README's "Scorer versioning")
  are independent. Bump the package version for any release; bump the scorer
  version only when scores would change.
- After publishing, the README's `pip install misnomer` instructions become
  accurate; remove the "not yet on PyPI" note in the README's Installation section.
