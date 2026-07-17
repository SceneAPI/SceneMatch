"""Install-time runtime provisioning for the Vismatch backend."""

from __future__ import annotations

import importlib.util
import os
import shlex
import subprocess
from typing import Any

TORCH_DEFAULT_DEVICE = "cuda"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"
TORCH_CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
TORCH_PACKAGES = ("torch", "torchvision", "torchaudio")


def _step(name: str, action: str, status: str, **extra: object) -> dict[str, object]:
    return {"name": name, "action": action, "status": status, **extra}


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _torch_device() -> str:
    device = os.environ.get("TORCH_DEVICE", TORCH_DEFAULT_DEVICE).strip().lower()
    if device not in {"cpu", "cuda"}:
        raise RuntimeError("TORCH_DEVICE must be either 'cpu' or 'cuda'")
    return device


def _torch_packages() -> list[str]:
    packages = shlex.split(os.environ.get("TORCH_PACKAGES", ""))
    return packages or list(TORCH_PACKAGES)


def _torch_index_url(device: str) -> str:
    if device == "cpu":
        return os.environ.get("TORCH_CPU_INDEX_URL", TORCH_CPU_INDEX_URL)
    return os.environ.get("TORCH_INDEX_URL", TORCH_INDEX_URL)


def _torch_state() -> tuple[str, str]:
    if not _installed("torch"):
        return "missing", "missing"

    import torch

    return str(torch.__version__), str(torch.version.cuda or "cpu")


def _torch_matches_device(device: str, state: tuple[str, str]) -> bool:
    _version, cuda = state
    if device == "cpu":
        return cuda == "cpu"
    return cuda not in {"cpu", "missing", ""}


def _ensure_torch_runtime(steps: list[dict[str, object]], *, force: bool) -> None:
    device = _torch_device()
    state = _torch_state()
    if not force and _torch_matches_device(device, state):
        version, cuda = state
        steps.append(
            _step(
                "torch_runtime",
                f"use installed {device} Torch",
                "skipped",
                torch_version=version,
                torch_cuda=cuda,
            )
        )
        return

    packages = _torch_packages()
    index_url = _torch_index_url(device)
    steps.append(
        _step(
            "torch_runtime",
            f"uv pip install --reinstall --index-url {index_url} {' '.join(packages)}",
            "running",
            device=device,
        )
    )
    subprocess.run(
        ["uv", "pip", "install", "--reinstall", "--index-url", index_url, *packages],
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
    )
    state = _torch_state()
    if not _torch_matches_device(device, state):
        version, cuda = state
        steps[-1]["status"] = "failed"
        steps[-1]["torch_version"] = version
        steps[-1]["torch_cuda"] = cuda
        raise RuntimeError(
            f"installed Torch does not match requested device {device!r}: "
            f"version={version}, cuda={cuda}"
        )
    version, cuda = state
    steps[-1]["status"] = "done"
    steps[-1]["torch_version"] = version
    steps[-1]["torch_cuda"] = cuda


def provision(*, dry_run: bool = False, force: bool = False) -> dict[str, Any]:
    if dry_run:
        return {
            "available": True,
            "provisioned": False,
            "steps": [
                _step(
                    "torch_runtime",
                    "uv pip install --reinstall --index-url <torch wheel index> torch torchvision torchaudio",
                    "planned",
                )
            ],
            "env": {},
            "warnings": [],
        }

    steps: list[dict[str, object]] = []
    _ensure_torch_runtime(steps, force=force)
    return {
        "available": True,
        "provisioned": True,
        "steps": steps,
        "env": {"TORCH_DEVICE": _torch_device()},
        "warnings": [],
    }
