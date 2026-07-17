from __future__ import annotations

import subprocess

import pytest

from sceneapi_match.vismatch import provisioning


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


def test_provision_dry_run_describes_cuda_torch_install() -> None:
    result = provisioning.provision(dry_run=True)

    assert result["steps"][0]["name"] == "torch_runtime"
    assert "torch torchvision torchaudio" in result["steps"][0]["action"]
