# sceneapi-match

One plugin package for the two image-matching providers that previously
shipped as separate plugin repos (`sfmapi_vismatch` and `sfmapi_hloc`).
Each provider keeps its own manifest, entry point, launchers, and module
layout under a shared import package:

| Provider id | Display name | Engine | Integration | Subpackage |
|---|---|---|---|---|
| `vismatch` | Vismatch | [gmberton/vismatch](https://github.com/gmberton/vismatch) matchers (torch) | portable match stages + `vismatch.*` backend actions + `sfmapi-plugin-http-v1` container service | `sceneapi_match.vismatch` |
| `hloc` | Hierarchical Localization | [cvg/Hierarchical-Localization](https://github.com/cvg/Hierarchical-Localization) (submodule) | portable feature/pair/match/map/localize stages + `hloc.*` backend actions over a subprocess runner | `sceneapi_match.hloc` |

Both providers register through the `sceneapi.backends` entry-point group
(the renamed core also reads the legacy group for one release) and speak
only the public `sceneapi.*` facades.

## Install and extras

```bash
uv pip install sceneapi-match          # both providers, light runtime
```

- `engine` — `kornia` + `vismatch` (the Vismatch in-process matcher
  runtime; CUDA torch arrives via the provisioner or container image).
- `server` — fastapi + uvicorn for the standalone Vismatch container
  service (the sceneapi core already carries both for the API launchers).
- `mcp` — fastmcp pin used by the `--mcp local` launcher mode.
- `dev` — pytest + ruff.

hloc deliberately has **no** engine extra: its heavy runtime (torch,
pycolmap, the upstream hloc checkout and its weights) is installed by the
provisioner (`sceneapi_match.hloc.provisioning.provision()`), exactly as
in `sfmapi-hloc`.

## Upstream hloc submodule

`third_party/hloc` is a **pinned gitlink that is not initialized by
default** (commit `c13273b`, `cvg/Hierarchical-Localization`). Initialize
it for real hloc execution against the bundled checkout and for the two
tests that compare the plugin's config/CLI allowlists with upstream:

```bash
git submodule update --init --recursive
```

Without it those two tests skip, the hloc backend degrades to
`capabilities() == set()` unless `SFMAPI_HLOC_ROOT` points at another
checkout, and the provisioner falls back to cloning its own copy into the
plugin cache.

## Running a provider

Console-script names are unchanged from the source repos:

```bash
sfmapi-vismatch-api        # sceneapi API preconfigured for vismatch
sfmapi-vismatch-service    # standalone sfmapi-plugin-http-v1 service (:8097)
sfmapi-vismatch-info       # runtime/version probe
sfmapi-hloc-api            # sceneapi API preconfigured for hloc
sfmapi-hloc-info           # runtime/version probe
```

`examples/run-server.ps1` starts the hloc API against the bundled
submodule. The Vismatch container image builds from the repo-root
`Dockerfile` (`docker build -t sceneapi-match .`), port 8097.

## Development

```bash
uv venv
uv sync --extra dev
uv run ruff check .
uv run pytest -q
```

`sceneapi` resolves from the sibling core checkout (`../sfmapi`) via
`[tool.uv.sources]`; CI checks out `SceneAPI/SceneAPI` into
`.deps/sceneapi` and installs this package `--no-deps`.

## Migration (supersedes sfmapi_vismatch + sfmapi_hloc)

This package supersedes the two per-provider repos, which are to be
archived by their owner.

- **Entry-point names are unchanged**: the backends group still exposes
  `vismatch` and `hloc`, so a deployment swaps packages without config
  changes. Only the group and the values move
  (`sfmapi.backends` → `sceneapi.backends`,
  `sfmapi_vismatch.plugin:plugin` → `sceneapi_match.vismatch.plugin:plugin`,
  `sfmapi_hloc.plugin:plugin` → `sceneapi_match.hloc.plugin:plugin`).
- **Console scripts are unchanged** (see above).
- **Manifest identity now names this repo**: `package_name`
  (`sceneapi-match` / `sceneapi-match[engine]`), `github_url`
  (`https://github.com/SceneAPI/SceneMatch.git`), `entry_points`, and the
  `uv` / `docker` / `container_service.image.build` coordinates all point
  here. Everything else in both manifests is carried verbatim — including
  the `compatibility.sfmapi` field name and value (wire/schema identity,
  Phase C), the `sfmapi-plugin-http-v1` protocol id, `SFMAPI_*` /
  `TORCH_*` env names (the core honors `SFMAPI_*` via one-release
  aliases), upstream projects, and torch build args.
- **Direct importers**: `sfmapi_vismatch.<module>` →
  `sceneapi_match.vismatch.<module>` and `sfmapi_hloc.<module>` →
  `sceneapi_match.hloc.<module>` (module sets unchanged; the hloc
  subprocess runner is `python -m sceneapi_match.hloc.runner`). ASGI
  module attributes: `sceneapi_match.vismatch.server:app`,
  `sceneapi_match.hloc.server:app`.

### Reconciliation notes

- `sceneapi_match/hloc/backend.py` computes the repo root for the bundled
  submodule from its own file path; the merge adds one package level, so
  `parents[2]` became `parents[3]`. No other engine logic changed.
- The hloc pyproject entry-point test now pins its own row instead of
  dict-equality — the group is shared with vismatch in the merged
  package.
- Three hloc tests need the bundled submodule contents — the two
  upstream-comparison tests
  (`test_feature_configs_match_checked_out_hloc_configs`,
  `test_cli_module_allowlist_matches_checked_out_hloc_scripts`) and
  `test_dry_run_uses_default_submodule_root` — and skip when it is
  uninitialized; CI initializes it and runs them.
- The Dockerfile installs the renamed core
  (`sceneapi @ git+https://github.com/SceneAPI/SceneAPI.git@${SFMAPI_REF}`);
  the `SFMAPI_REF` build-arg name is kept because the vismatch manifest's
  `container_service.image.build.args` references it.
- Engine-facing error strings still name the old dists (e.g. "Install
  sfmapi-vismatch[engine]"), matching the sceneapi-3dgs merge precedent
  of leaving engine messages untouched; sweep candidate for the W9
  coordinate pass.
- `sceneapi_match.vismatch.__version__` (served by the container
  service's `/version`) moved 0.0.1 → 0.1.0 with the distribution; the
  backend adapters' internal `version` attributes are untouched.
- The vismatch container service still declares protocol_version "1.0",
  as its source manifest does (manifests carried verbatim).
- Extras are the union of the sources; hloc's empty `server` extra is
  absorbed by vismatch's (fastapi + uvicorn).
- Only the single CI workflow is ported (sceneapi-3dgs pattern). The hloc
  repo's scheduled `integration.yml` and PyPI `release.yml` were not
  carried over; re-adding them is deferred to the org/PyPI wiring in W9.

## License

The plugin code is Apache-2.0 (`LICENSE`). Upstream hloc stays Apache-2.0
(`LICENSES/Hierarchical-Localization-Apache-2.0.txt`,
`THIRD_PARTY_NOTICES.md`). Vismatch model weights keep their upstream
model-specific licenses.
