from __future__ import annotations

from sceneapi_match.vismatch.plugin import get_plugin_manifest, plugin


def test_manifest_declares_uv_docker_and_container_service_modes() -> None:
    manifest = get_plugin_manifest()
    assert manifest["plugin_id"] == "vismatch"
    assert manifest["runtime_modes"]["uv"]["package"] == "sceneapi-match[engine]"
    assert manifest["runtime_modes"]["docker"]["build_context"].endswith("SceneMatch.git")
    assert manifest["runtime_modes"]["container_service"]["protocol"] == "sfmapi-plugin-http-v1"
    assert "vismatch.matcher" in manifest["config_schemas"]
    assert "vismatch.matches.database" in manifest["artifact_contracts"]
    assert manifest["compatibility"]["torch"]["device"] == "cuda"
    assert manifest["compatibility"]["torch"]["install_env"]["TORCH_DEVICE"] == "cuda"


def test_plugin_registers_backend_with_provider() -> None:
    calls: list[tuple[str, object, list[str] | None]] = []

    def register_backend(name: str, factory: object, *, providers: list[str] | None = None) -> None:
        calls.append((name, factory, providers))

    plugin.register(register_backend)

    assert calls
    assert calls[0][0] == "vismatch"
    assert calls[0][2] == ["vismatch"]
