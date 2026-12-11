# Publishing misnomer to PyPI

misnomer is published on PyPI: <https://pypi.org/project/misnomer/>.
Version 0.1.0 was uploaded on 2026-12-11. Packaging is set up: `uv build`
produces an sdist and wheel from `pyproject.toml` (build backend `uv_build`),
and both include `src/misnomer/data/`, `LICENSE`, and `NOTICE`.

The sections on the first release are kept for reference; for later
releases, see "Every release" at the end.

## Before the first release

1. **License (done).** The code is Apache-2.0: `LICENSE` and `NOTICE` at the
   repo root, and `license = "Apache-2.0"` plus `license-files` in
   `pyproject.toml`, so both files ship in the sdist and wheel. Keep `NOTICE`
   current if you bundle more third-party data.
2. **Check the metadata** in `pyproject.toml`: `version`, `description`,
   `authors`, `requires-python`, and `[project.urls]`. Consider adding
   `classifiers` and `keywords` for search.
3. **README images use absolute URLs.** PyPI renders `README.md` as the
   project page but cannot resolve relative image paths, so the logo points at
   `https://raw.githubusercontent.com/apjanco/misnomer/main/…`. The 0.1.0 page
   predates this fix; it takes effect with the next release, since a release's
   description cannot be changed after upload.
4. **Run the checks:** `uv sync --all-extras --group dev && uv run pytest -q`.

## Test on TestPyPI first

TestPyPI is a separate sandbox index with its own account
(https://test.pypi.org/account/register/).

```bash
rm -rf dist && uv build
# create an API token at https://test.pypi.org/manage/account/token/
uv publish --publish-url https://test.pypi.org/legacy/ --token <testpypi-token>

# install it in a throwaway environment: real PyPI first, TestPyPI only for
# packages PyPI lacks (i.e. misnomer, until it is published there)
uv run --isolated --no-project \
  --index https://pypi.org/simple/ --default-index https://test.pypi.org/simple/ \
  --with "misnomer[model]" -- misnomer version
```

Don't list TestPyPI first or use `--index-strategy unsafe-best-match`: anyone can
upload to TestPyPI, so it holds partial copies of popular packages (e.g. a
scipy 1.17.1 without Linux/Python 3.11 wheels), and uv then tries to build
them from source. Once misnomer is on real PyPI, the PyPI-first order above
would pick the PyPI copy instead, so this test only checks a TestPyPI upload
while the name is still unpublished on PyPI.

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
- Build from a clean tree on the commit you tag: `rm -rf dist && uv build`.
- Check the rendered description on TestPyPI first if the README changed;
  it cannot be edited on PyPI once a version is uploaded.
