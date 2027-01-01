# Releasing

Pushing a version tag publishes two packages to PyPI: `demo-lint-core` (the optional Rust
kernels) and then `demo-lint`. [release.yml](../.github/workflows/release.yml) does it with
[trusted publishing](https://docs.pypi.org/trusted-publishers/), so no API token is stored.

## One-time setup on PyPI

On <https://pypi.org/manage/account/publishing/>, add two pending publishers for GitHub:

| Field | First | Second |
|---|---|---|
| PyPI project name | `demo-lint-core` | `demo-lint` |
| Owner | `cagdasmert` | `cagdasmert` |
| Repository name | `demo-lint` | `demo-lint` |
| Workflow name | `release.yml` | `release.yml` |
| Environment name | `pypi-core` | `pypi` |

The environment names differ because PyPI needs to tell the two publishers apart. GitHub creates
both environments on the first run. To approve each upload by hand, create them earlier under
Settings → Environments and add yourself as a required reviewer.

## Each release

1. Set the same version in `pyproject.toml`, `src/demo_lint/__init__.py`, `rust/pyproject.toml`
   and `rust/Cargo.toml`, then run `uv lock` and `cargo check` (in `rust/`) to update the lock
   files. The workflow stops if the versions differ from the tag.
2. Run the LeRobot round-trip tests, which CI skips: `uv run --all-extras pytest -m slow`.
3. Merge to `main` and wait for CI to pass.
4. Tag and push:

   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

PyPI never accepts the same version twice, so a bad release needs a new version number.
