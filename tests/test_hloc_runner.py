from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from sceneapi_match.hloc.runner import (
    _prepare_dir_checkpoint,
    _validate_pairs_reference_model,
    run_pairs_poses,
)


def test_pairs_poses_rejects_impossible_neighbor_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    pairs_from_poses = SimpleNamespace(
        main=lambda *args, **kwargs: pytest.fail("upstream runner should not be called")
    )
    hloc = ModuleType("hloc")
    hloc.pairs_from_poses = pairs_from_poses
    utils = ModuleType("hloc.utils")
    read_write_model = ModuleType("hloc.utils.read_write_model")
    read_write_model.read_images_binary = lambda path: {1: object()}

    monkeypatch.setitem(sys.modules, "hloc", hloc)
    monkeypatch.setitem(sys.modules, "hloc.utils", utils)
    monkeypatch.setitem(sys.modules, "hloc.utils.read_write_model", read_write_model)

    with pytest.raises(ValueError, match="num_matched must be smaller"):
        run_pairs_poses(
            {
                "model_path": str(tmp_path / "model"),
                "pairs_path": str(tmp_path / "pairs.txt"),
                "num_matched": 1,
            }
        )


def test_triangulate_pair_validation_rejects_non_registered_images(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    pycolmap = ModuleType("pycolmap")

    class Reconstruction:
        def __init__(self, path):
            self.images = {
                1: SimpleNamespace(name="registered-a.jpg"),
                2: SimpleNamespace(name="registered-b.jpg"),
            }

    pycolmap.Reconstruction = Reconstruction
    monkeypatch.setitem(sys.modules, "pycolmap", pycolmap)

    pairs = tmp_path / "pairs.txt"
    pairs.write_text("registered-a.jpg missing.jpg\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"missing from model: missing\.jpg"):
        _validate_pairs_reference_model(tmp_path / "model", pairs)


def test_prepare_dir_checkpoint_uses_explicit_env_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"checkpoint")
    hub = tmp_path / "hub"

    torch = SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: str(hub)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("SFMAPI_HLOC_DIR_CHECKPOINT", str(source))

    _prepare_dir_checkpoint({"model": {"name": "dir", "model_name": "Resnet-101-AP-GeM"}})

    assert (hub / "dirtorch" / "Resnet-101-AP-GeM.pt").read_bytes() == b"checkpoint"
