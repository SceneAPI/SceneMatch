from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sceneapi_match.vismatch.backend import VismatchBackend
from sceneapi_match.vismatch.engine import DeterministicVismatchEngine, VismatchEngine


def _backend() -> VismatchBackend:
    return VismatchBackend(engine=DeterministicVismatchEngine())


class RecordingProgress:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def phase_progress(self, phase: str, *, current: int, total: int) -> None:
        self.calls.append((phase, current, total))


def test_backend_contracts_pass_with_available_engine() -> None:
    pytest.importorskip("sceneapi.backends")
    from sceneapi.backends import (
        assert_backend_action_contract,
        assert_backend_artifact_contract,
        assert_backend_config_contract,
        assert_backend_contract,
    )

    backend = _backend()
    assert_backend_contract(backend)
    assert_backend_action_contract(backend)
    assert_backend_config_contract(backend)
    assert_backend_artifact_contract(backend)


def test_match_explicit_writes_colmap_rows(
    tmp_path: Path,
    image_root: Path,
    colmap_db: Path,
) -> None:
    pairs_path = tmp_path / "pairs.txt"
    pairs_path.write_text("a.jpg b.jpg\n", encoding="utf-8")

    result = _backend().match(
        database_path=colmap_db,
        mode="explicit",
        options={
            "pairs": {"pairs_path": str(pairs_path)},
            "image_root": str(image_root),
            "model": "romav2",
        },
    )

    assert result["matcher"] == "romav2"
    assert result["num_pairs"] == 1
    assert result["num_matches"] == 4
    with sqlite3.connect(colmap_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM keypoints").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 1


def test_match_progress_uses_core_phase_name(
    tmp_path: Path,
    image_root: Path,
    colmap_db: Path,
) -> None:
    pairs_path = tmp_path / "pairs.txt"
    pairs_path.write_text("a.jpg b.jpg\n", encoding="utf-8")
    progress = RecordingProgress()

    _backend().match(
        database_path=colmap_db,
        mode="explicit",
        options={
            "pairs": {"pairs_path": str(pairs_path)},
            "image_root": str(image_root),
            "model": "romav2",
        },
        progress=progress,
    )

    assert progress.calls == [("matching", 0, 1), ("matching", 1, 1)]


def test_match_exhaustive_and_sequential_modes(image_root: Path, colmap_db: Path) -> None:
    exhaustive = _backend().match(
        database_path=colmap_db,
        mode="exhaustive",
        options={"image_root": str(image_root), "model": "xfeat"},
    )
    assert exhaustive["num_pairs"] == 3

    sequential = _backend().match(
        database_path=colmap_db,
        mode="sequential",
        options={
            "image_root": str(image_root),
            "model": "xfeat",
            "overlap": 1,
        },
    )
    assert sequential["num_pairs"] == 2


def test_action_catalog_and_model_listing() -> None:
    backend = _backend()
    actions = backend.list_backend_actions(include_schemas=True)
    assert "vismatch.match_pairs" in {item["action_id"] for item in actions}

    models = backend.run_backend_action("vismatch.list_models", {})
    assert models["default_model"] == "xfeat"
    assert "xfeat" in models["usable_models"]
    assert "superpoint-lightglue" not in models["usable_models"]
    assert "zippypoint" not in models["usable_models"]
    assert "zippypoint" in models["unavailable_models"]
    assert any(item["model_id"] == "aliked-lightglue" for item in models["models"])


def test_match_pairs_action_emits_coordinate_json(
    tmp_path: Path,
    image_root: Path,
) -> None:
    result = _backend().run_backend_action(
        "vismatch.match_pairs",
        {
            "image_root": str(image_root),
            "model": "xfeat",
            "image_pairs": [{"image_name1": "a.jpg", "image_name2": "b.jpg"}],
        },
        workspace=tmp_path,
    )

    output_path = Path(result["output_path"])
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["num_matches"] == 4
    assert payload["pairs"][0]["image_name1"] == "a.jpg"


def test_validate_rejects_unknown_model() -> None:
    result = _backend().validate_backend_action(
        "vismatch.inspect_model",
        {"model": "not-a-model"},
    )
    assert result["valid"] is False
    assert "unknown Vismatch model" in result["errors"][0]["message"]


def test_validate_rejects_known_but_unusable_model() -> None:
    result = _backend().validate_backend_action(
        "vismatch.inspect_model",
        {"model": "superpoint-lightglue"},
    )
    assert result["valid"] is False
    assert "not available for use" in result["errors"][0]["message"]


def test_validate_rejects_requested_model_not_provided_by_vismatch() -> None:
    result = _backend().validate_backend_action(
        "vismatch.inspect_model",
        {"model": "sift-superglue"},
    )
    assert result["valid"] is False
    assert "does not provide a SIFT+SuperGlue model" in result["errors"][0]["message"]


def test_minimaroma_alias_runs_as_minima_roma() -> None:
    result = _backend().run_backend_action("vismatch.inspect_model", {"model": "minimaroma"})
    assert result["model"]["model_id"] == "minima-roma"


def test_matcher_schema_exposes_only_usable_models() -> None:
    schema = _backend().list_backend_config_schemas(include_schemas=True)[1]["option_schema"]
    enum = schema["properties"]["model"]["enum"]
    assert enum == [
        "romav2",
        "loma",
        "minima-roma",
        "sift-lightglue",
        "aliked-lightglue",
        "xfeat",
    ]
    assert "superpoint-lightglue" not in enum
    assert "zippypoint" not in enum


def test_engine_uses_vismatch_device_env_when_device_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeModule:
        @staticmethod
        def get_matcher(model: str, **kwargs: object) -> object:
            captured["model"] = model
            captured.update(kwargs)
            return object()

    monkeypatch.setenv("VISMATCH_DEVICE", "cuda")
    monkeypatch.setattr("importlib.import_module", lambda name: FakeModule())

    VismatchEngine()._matcher(model="xfeat", options={})

    assert captured["model"] == "xfeat"
    assert captured["device"] == "cuda"


def test_runtime_versions_reports_torch_build() -> None:
    versions = VismatchEngine().runtime_versions()

    assert "vismatch" in versions
    assert versions["torch"]
    assert versions["torch_cuda"]
