from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

# `SfmapiBackendPlugin` is the per-plugin name this module has always
# exported; alias the canonical sceneapi.backends.Plugin so downstream
# consumers (and the existing __all__) keep working.
from sceneapi.backends import Plugin as SfmapiBackendPlugin

from .backend import PORTABLE_CAPABILITIES, VismatchBackend


class ProviderManifestDict(TypedDict):
    provider_id: str
    display_name: str
    capabilities: list[str]
    backend_actions: list[str]
    priority_hint: int


class PluginManifestDict(TypedDict):
    schema_version: int
    plugin_id: str
    display_name: str
    description: str
    package_name: str
    github_url: str
    entry_points: list[str]
    providers: list[ProviderManifestDict]
    runtime_modes: dict[str, Any]
    capabilities: list[str]
    backend_actions: list[str]
    config_schemas: list[str]
    artifact_contracts: list[str]
    licenses: list[dict[str, str]]
    upstream_projects: list[dict[str, str]]
    compatibility: dict[str, Any]
    conformance: dict[str, str]
    trust_tier: str


CAPABILITIES = list(PORTABLE_CAPABILITIES)
BACKEND_ACTIONS = ["vismatch.*"]
CONFIG_SCHEMAS = ["vismatch.matcher", "vismatch.pairs"]
ARTIFACT_CONTRACTS = [
    "vismatch.matches.coordinates",
    "vismatch.matches.database",
    "vismatch.matches.database_pairs",
]
TORCH_RUNTIME = {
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


manifest: PluginManifestDict = {
    "schema_version": 1,
    "plugin_id": "vismatch",
    "display_name": "Vismatch",
    "description": (
        "Backend plugin for Vismatch pairwise image matching models. The plugin writes "
        "COLMAP keypoints/matches for downstream sfmapi verification and mapping; "
        "individual model licenses remain upstream model-specific."
    ),
    "package_name": "sceneapi-match[engine]",
    "github_url": "https://github.com/SceneAPI/SceneMatch.git",
    "entry_points": ["sceneapi_match.vismatch.plugin:plugin"],
    "providers": [
        {
            "provider_id": "vismatch",
            "display_name": "Vismatch",
            "capabilities": CAPABILITIES,
            "backend_actions": BACKEND_ACTIONS,
            "priority_hint": 35,
        }
    ],
    "runtime_modes": {
        "uv": {
            "source": "git",
            "url": "https://github.com/SceneAPI/SceneMatch.git",
            "ref": "main",
            "package": "sceneapi-match[engine]",
        },
        "docker": {
            "image": None,
            "build_context": "https://github.com/SceneAPI/SceneMatch.git",
        },
        "container_service": {
            "protocol": "sfmapi-plugin-http-v1",
            "protocol_version": "1.0",
            "service": {
                "default_url": "http://127.0.0.1:8097",
                "url_env": "SFMAPI_VISMATCH_SERVICE_URL",
            },
            "image": {
                "build": {
                    "source": "git",
                    "context": "https://github.com/SceneAPI/SceneMatch.git",
                    "dockerfile": "Dockerfile",
                    "ref": "main",
                    "args": {
                        "SFMAPI_REF": "main",
                        "TORCH_DEVICE": "cuda",
                        "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu128",
                        "TORCH_CPU_INDEX_URL": "https://download.pytorch.org/whl/cpu",
                        "TORCH_PACKAGES": "torch torchvision torchaudio",
                        "VISMATCH_DEVICE": "cuda",
                    },
                }
            },
            "object_store": {
                "url_env": "SFMAPI_PLUGIN_OBJECT_STORE_URL",
                "input_prefix": "vismatch/input/",
                "output_prefix": "vismatch/output/",
            },
            "cache": {
                "policy": "read_write",
                "scope": "plugin",
                "path": "/sfmapi/cache",
            },
            "provenance": {
                "image_digest_required": False,
                "source_revision": "main",
            },
            "healthcheck": {"path": "/healthz", "timeout_seconds": 5},
            "execution": {
                "path": "/execute",
                "timeout_seconds": 3600,
                "mounts": {
                    "input_path": "/sfmapi/input",
                    "output_path": "/sfmapi/output",
                    "work_path": "/sfmapi/work",
                    "log_path": "/sfmapi/logs",
                },
                "gpu": "optional",
                "env": ["HF_HOME", "TORCH_HOME", "TORCH_DEVICE", "VISMATCH_DEVICE"],
                "secrets": ["HF_TOKEN"],
                "retry": {"max_attempts": 2, "backoff_seconds": 0},
                "shutdown_timeout_seconds": 10,
                "log_collection": "both",
                "artifact_collection": True,
            },
        },
    },
    "capabilities": CAPABILITIES,
    "backend_actions": BACKEND_ACTIONS,
    "config_schemas": CONFIG_SCHEMAS,
    "artifact_contracts": ARTIFACT_CONTRACTS,
    "licenses": [{"name": "Apache-2.0"}],
    "upstream_projects": [
        {
            "name": "Vismatch",
            "url": "https://github.com/gmberton/vismatch",
            "license": "BSD-3-Clause",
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
    "trust_tier": "community",
}


def backend_factory() -> VismatchBackend:
    return VismatchBackend()


def get_plugin_manifest() -> PluginManifestDict:
    return manifest


def register(register_backend: Callable[..., None]) -> None:
    provider_ids = [str(provider["provider_id"]) for provider in manifest["providers"]]
    try:
        register_backend("vismatch", backend_factory, providers=provider_ids)
    except TypeError:
        register_backend("vismatch", backend_factory)


plugin = SfmapiBackendPlugin(
    manifest=manifest,
    backend_name="vismatch",
    backend_factory=backend_factory,
)


__all__ = [
    "ARTIFACT_CONTRACTS",
    "BACKEND_ACTIONS",
    "CAPABILITIES",
    "CONFIG_SCHEMAS",
    "TORCH_RUNTIME",
    "PluginManifestDict",
    "SfmapiBackendPlugin",
    "backend_factory",
    "get_plugin_manifest",
    "manifest",
    "plugin",
    "register",
]
