from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sceneapi_match.hloc import provisioning


def test_runtime_install_requires_lightglue(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    steps: list[dict[str, object]] = []
    calls: list[list[str]] = []

    def fake_installed(module: str) -> bool:
        return module != "lightglue"

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        assert kwargs["stdin"] is subprocess.DEVNULL
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(provisioning, "_installed", fake_installed)
    monkeypatch.setattr(subprocess, "run", fake_run)

    provisioning._install_runtime(tmp_path, steps)

    assert steps == [
        {
            "name": "hloc_dependencies",
            "action": f"uv pip install -e {tmp_path}",
            "status": "done",
        }
    ]
    assert calls == [["uv", "pip", "install", "-e", str(tmp_path)]]


def test_runtime_install_skips_when_lightglue_is_present(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    steps: list[dict[str, object]] = []

    monkeypatch.setattr(provisioning, "_installed", lambda module: True)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("no install"))

    provisioning._install_runtime(tmp_path, steps)

    assert steps == [
        {
            "name": "hloc_dependencies",
            "action": "use installed HLOC dependencies",
            "status": "skipped",
        }
    ]


def test_torch_runtime_reinstalls_when_installed_wheel_is_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps: list[dict[str, object]] = []
    calls: list[list[str]] = []
    states = iter([("2.12.0+cpu", "cpu"), ("2.11.0+cu128", "12.8")])

    monkeypatch.setattr(provisioning, "_torch_state", lambda: next(states))

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        assert kwargs["stdin"] is subprocess.DEVNULL
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    provisioning._ensure_torch_runtime(steps, force=False)

    assert steps == [
        {
            "name": "torch_runtime",
            "action": (
                "uv pip install --reinstall --index-url "
                "https://download.pytorch.org/whl/cu128 torch torchvision torchaudio"
            ),
            "status": "done",
            "device": "cuda",
            "torch_version": "2.11.0+cu128",
            "torch_cuda": "12.8",
        }
    ]
    assert calls == [
        [
            "uv",
            "pip",
            "install",
            "--reinstall",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
            "torch",
            "torchvision",
            "torchaudio",
        ]
    ]


def test_optional_runtime_installs_sklearn_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps: list[dict[str, object]] = []
    calls: list[list[str]] = []

    monkeypatch.setattr(provisioning, "_installed", lambda module: module != "sklearn")

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        assert kwargs["stdin"] is subprocess.DEVNULL
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    provisioning._install_optional_runtime(steps)

    assert steps == [
        {
            "name": "hloc_optional_dependencies",
            "action": "uv pip install scikit-learn",
            "status": "done",
        }
    ]
    assert calls == [["uv", "pip", "install", "scikit-learn"]]


def test_torch_hub_trust_adds_noninteractive_retrieval_repos(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    steps: list[dict[str, object]] = []

    monkeypatch.setattr(provisioning, "_installed", lambda module: module == "torch")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: str(tmp_path / "hub"))),
    )

    provisioning._ensure_torch_hub_trust(steps)

    trusted = (tmp_path / "hub" / "trusted_list").read_text(encoding="utf-8").splitlines()
    assert trusted == ["yxgeee_OpenIBL", "gmberton_MegaLoc"]
    assert steps == [
        {
            "name": "torch_hub_trust",
            "action": "add Torch Hub trust entries: yxgeee_OpenIBL, gmberton_MegaLoc",
            "status": "done",
        }
    ]


def test_dir_checkpoint_warning_when_dir_is_not_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provisioning, "available_retrieval_configs", lambda: ("netvlad",))

    warnings = provisioning._dir_checkpoint_warnings()

    assert warnings
    assert "SFMAPI_HLOC_DIR_CHECKPOINT" in warnings[0]
