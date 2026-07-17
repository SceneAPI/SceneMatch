from __future__ import annotations

from collections.abc import Callable
from typing import Any, NotRequired, TypedDict

from .backend import HlocBackend


class ProviderManifest(TypedDict):
    provider_id: str
    display_name: str
    capabilities: list[str]
    backend_actions: list[str]
    priority_hint: int


class UvRuntime(TypedDict):
    source: str
    url: str
    ref: str
    package: str


class RuntimeModes(TypedDict):
    uv: UvRuntime
    docker: dict[str, Any] | None


class TorchRuntime(TypedDict):
    policy: str
    device: str
    index_url: str
    cpu_index_url: str
    packages: list[str]
    install_env: dict[str, str]


class Compatibility(TypedDict):
    sfmapi: str
    python: str
    os: list[str]
    cuda: str
    torch: TorchRuntime


class Conformance(TypedDict):
    status: str
    suite: str


class LicenseInfo(TypedDict):
    name: str


class UpstreamProject(TypedDict):
    name: str
    url: str
    license: NotRequired[str]


class PluginManifest(TypedDict):
    schema_version: int
    plugin_id: str
    display_name: str
    description: str
    package_name: str
    github_url: str
    entry_points: list[str]
    providers: list[ProviderManifest]
    runtime_modes: RuntimeModes
    capabilities: list[str]
    backend_actions: list[str]
    config_schemas: list[str]
    artifact_contracts: list[str]
    licenses: list[LicenseInfo]
    upstream_projects: list[UpstreamProject]
    compatibility: Compatibility
    conformance: Conformance
    trust_tier: str


# Must stay identical to ``HlocBackend.capabilities()`` — every entry is
# a portable sfmapi capability backed by a real runner.py wrapper.
# ``matches.verify`` is intentionally omitted: hloc has no standalone
# geometric-verification stage (see ``HlocBackend.verify_matches``).
CAPABILITIES = list(HlocBackend.PORTABLE_CAPABILITIES)

# Must stay identical to the ids emitted by
# ``HlocBackend.list_backend_config_schemas`` and
# ``HlocBackend.list_backend_artifact_contracts``.
CONFIG_SCHEMAS = ["hloc.features", "hloc.matcher", "hloc.pairs.retrieval"]
ARTIFACT_CONTRACTS = ["hloc.features", "hloc.matches", "hloc.matches_pairs", "hloc.pairs"]
TORCH_RUNTIME: TorchRuntime = {
    "policy": "recommended",
    "device": "cuda",
    "index_url": "https://download.pytorch.org/whl/cu128",
    "cpu_index_url": "https://download.pytorch.org/whl/cpu",
    "packages": ["torch", "torchvision", "torchaudio"],
    "install_env": {
        "TORCH_DEVICE": "cuda",
        "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu128",
        "TORCH_CPU_INDEX_URL": "https://download.pytorch.org/whl/cpu",
        "TORCH_PACKAGES": "torch torchvision torchaudio",
    },
}

MANIFEST: PluginManifest = {
    "schema_version": 1,
    "plugin_id": "hloc",
    "display_name": "Hierarchical Localization",
    "description": "Backend plugin for hloc feature, retrieval, matching, and localization workflows.",
    "package_name": "sceneapi-match",
    "github_url": "https://github.com/SceneAPI/SceneMatch.git",
    "entry_points": ["sceneapi_match.hloc.plugin:plugin"],
    "providers": [
        {
            "provider_id": "hloc",
            "display_name": "hloc",
            "capabilities": CAPABILITIES,
            "backend_actions": ["hloc.*"],
            "priority_hint": 10,
        }
    ],
    "runtime_modes": {
        "uv": {
            "source": "git",
            "url": "https://github.com/SceneAPI/SceneMatch.git",
            "ref": "main",
            "package": "sceneapi-match",
        },
        "docker": None,
    },
    "capabilities": CAPABILITIES,
    "backend_actions": ["hloc.*"],
    "config_schemas": CONFIG_SCHEMAS,
    "artifact_contracts": ARTIFACT_CONTRACTS,
    "licenses": [{"name": "Apache-2.0"}],
    "upstream_projects": [
        {
            "name": "Hierarchical Localization",
            "url": "https://github.com/cvg/Hierarchical-Localization",
            "license": "Apache-2.0",
        }
    ],
    "compatibility": {
        "sfmapi": ">=0.0.1",
        "python": ">=3.12,<3.13",
        "os": ["windows", "linux"],
        "cuda": "recommended",
        "torch": TORCH_RUNTIME,
    },
    "conformance": {"status": "not_run", "suite": "sfmapi-bench"},
    "trust_tier": "official",
}


def backend_factory() -> HlocBackend:
    return HlocBackend()


# `SfmapiHlocPlugin` is the per-plugin name this module has always
# exported; alias the canonical sceneapi.backends.Plugin so downstream
# consumers (and the existing __all__) keep working.
from sceneapi.backends import Plugin as SfmapiHlocPlugin  # noqa: E402

plugin = SfmapiHlocPlugin(
    manifest=MANIFEST,
    backend_name="hloc",
    backend_factory=backend_factory,
)


def get_plugin_manifest() -> PluginManifest:
    return MANIFEST


def register(register_backend: Callable[..., None]) -> None:
    plugin.register(register_backend)


__all__ = [
    "ARTIFACT_CONTRACTS",
    "CAPABILITIES",
    "CONFIG_SCHEMAS",
    "MANIFEST",
    "PluginManifest",
    "SfmapiHlocPlugin",
    "backend_factory",
    "get_plugin_manifest",
    "plugin",
    "register",
]
