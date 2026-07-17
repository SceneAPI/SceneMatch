"""Install-time runtime provisioning for the HLOC backend."""

from __future__ import annotations

import importlib.util
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

from .backend import (
    DEFAULT_HLOC_ROOT,
    DIR_MODEL_NAME,
    available_retrieval_configs,
    resolve_hloc_root,
)

SOURCE_REPO = "https://github.com/cvg/Hierarchical-Localization.git"
SOURCE_REF = "v1.4"
D2NET_MODEL_URL = "https://dusmanu.com/files/d2-net/d2_tf.pth"
OPTIONAL_RUNTIME_PACKAGES = {
    "sklearn": "scikit-learn",
    "huggingface_hub": "huggingface-hub",
    "safetensors": "safetensors",
}
TORCH_DEFAULT_DEVICE = "cuda"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"
TORCH_CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
TORCH_PACKAGES = ("torch", "torchvision", "torchaudio")
TORCH_HUB_TRUSTED_REPOS = ("yxgeee_OpenIBL", "gmberton_MegaLoc")
DIR_CHECKPOINT_DOC_URL = "https://github.com/naver/deep-image-retrieval#pre-trained-models"


def _cache_root() -> Path:
    override = os.environ.get("SFMAPI_PLUGIN_CACHE")
    if override:
        return Path(os.path.expandvars(override)).expanduser() / "hloc"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "sfmapi" / "plugins" / "hloc"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "sfmapi" / "plugins" / "hloc"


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


def _ensure_torch_runtime(
    steps: list[dict[str, object]], *, force: bool, name: str = "torch_runtime"
) -> None:
    device = _torch_device()
    state = _torch_state()
    if not force and _torch_matches_device(device, state):
        version, cuda = state
        steps.append(
            _step(
                name,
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
            name,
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


def _source_root(*, force: bool, steps: list[dict[str, object]]) -> Path:
    existing = resolve_hloc_root(None)
    if existing and existing != DEFAULT_HLOC_ROOT:
        return existing
    if DEFAULT_HLOC_ROOT.exists():
        return DEFAULT_HLOC_ROOT

    source = _cache_root() / "source"
    if source.exists():
        if force:
            steps.append(_step("hloc_source", "update existing HLOC checkout", "running"))
            subprocess.run(
                ["git", "-C", str(source), "fetch", "--tags", "--prune"],
                check=True,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
            )
            subprocess.run(
                ["git", "-C", str(source), "checkout", SOURCE_REF],
                check=True,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
            )
            steps[-1]["status"] = "done"
        return source

    source.parent.mkdir(parents=True, exist_ok=True)
    steps.append(_step("hloc_source", f"clone {SOURCE_REPO}@{SOURCE_REF}", "running"))
    subprocess.run(
        [
            "git",
            "clone",
            "--branch",
            SOURCE_REF,
            "--depth",
            "1",
            "--recurse-submodules",
            "--shallow-submodules",
            SOURCE_REPO,
            str(source),
        ],
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
    )
    steps[-1]["status"] = "done"
    return source


def _ensure_submodules(root: Path, steps: list[dict[str, object]]) -> None:
    if not (root / ".gitmodules").exists():
        return
    steps.append(_step("hloc_submodules", "git submodule update --init --recursive", "running"))
    subprocess.run(
        ["git", "-C", str(root), "submodule", "update", "--init", "--recursive"],
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
    )
    steps[-1]["status"] = "done"


def _install_runtime(root: Path, steps: list[dict[str, object]]) -> None:
    if all(_installed(module) for module in ("hloc", "torch", "pycolmap", "lightglue")):
        steps.append(_step("hloc_dependencies", "use installed HLOC dependencies", "skipped"))
        return

    steps.append(_step("hloc_dependencies", f"uv pip install -e {root}", "running"))
    subprocess.run(
        ["uv", "pip", "install", "-e", str(root)],
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
    )
    steps[-1]["status"] = "done"


def _install_optional_runtime(steps: list[dict[str, object]]) -> None:
    missing = [
        package for module, package in OPTIONAL_RUNTIME_PACKAGES.items() if not _installed(module)
    ]
    if not missing:
        steps.append(
            _step(
                "hloc_optional_dependencies", "use installed optional HLOC dependencies", "skipped"
            )
        )
        return

    steps.append(
        _step("hloc_optional_dependencies", f"uv pip install {' '.join(missing)}", "running")
    )
    subprocess.run(
        ["uv", "pip", "install", *missing],
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
    )
    steps[-1]["status"] = "done"


def _ensure_torch_hub_trust(steps: list[dict[str, object]]) -> None:
    if not _installed("torch"):
        steps.append(
            _step("torch_hub_trust", "trust OpenIBL and MegaLoc Torch Hub repos", "skipped")
        )
        steps[-1]["reason"] = "torch is not installed yet"
        return

    import torch

    hub_dir = Path(torch.hub.get_dir())
    hub_dir.mkdir(parents=True, exist_ok=True)
    trusted_list = hub_dir / "trusted_list"
    existing = set()
    if trusted_list.exists():
        existing = {
            line.strip()
            for line in trusted_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    missing = [repo for repo in TORCH_HUB_TRUSTED_REPOS if repo not in existing]
    if not missing:
        steps.append(_step("torch_hub_trust", "use existing Torch Hub trust entries", "skipped"))
        return

    steps.append(
        _step("torch_hub_trust", f"add Torch Hub trust entries: {', '.join(missing)}", "running")
    )
    with trusted_list.open("a", encoding="utf-8") as file:
        for repo in missing:
            file.write(f"{repo}\n")
    steps[-1]["status"] = "done"


def _ensure_model_weights(root: Path, steps: list[dict[str, object]]) -> None:
    d2net_model = root / "third_party" / "d2net" / "models" / "d2_tf.pth"
    if d2net_model.exists() and d2net_model.stat().st_size > 0:
        steps.append(_step("d2net_weights", "use existing D2Net weights", "skipped"))
        return
    d2net_model.parent.mkdir(parents=True, exist_ok=True)
    steps.append(_step("d2net_weights", f"download {D2NET_MODEL_URL}", "running"))
    urlretrieve(D2NET_MODEL_URL, d2net_model)
    steps[-1]["status"] = "done"


def _dir_checkpoint_warnings() -> list[str]:
    if "dir" in available_retrieval_configs():
        return []
    return [
        (
            "HLOC DIR retrieval is not advertised as install-ready because "
            f"the upstream {DIR_MODEL_NAME}.pt checkpoint is distributed via "
            "Google Drive and is not reliably downloadable noninteractively. "
            "Download the official checkpoint from "
            f"{DIR_CHECKPOINT_DOC_URL} and set SFMAPI_HLOC_DIR_CHECKPOINT to "
            "enable the dir feature config."
        )
    ]


def provision(*, dry_run: bool = False, force: bool = False) -> dict[str, Any]:
    steps: list[dict[str, object]] = []
    warnings = _dir_checkpoint_warnings()
    if dry_run:
        return {
            "available": True,
            "provisioned": False,
            "steps": [
                _step("hloc_source", f"clone or reuse HLOC checkout at {SOURCE_REF}", "planned"),
                _step("hloc_submodules", "initialize HLOC third_party submodules", "planned"),
                _step(
                    "torch_runtime",
                    "uv pip install --reinstall --index-url <torch wheel index> torch torchvision torchaudio",
                    "planned",
                ),
                _step("hloc_dependencies", "uv pip install -e <hloc checkout>", "planned"),
                _step(
                    "hloc_optional_dependencies",
                    "uv pip install scikit-learn huggingface-hub safetensors",
                    "planned",
                ),
                _step("torch_hub_trust", "trust OpenIBL and MegaLoc Torch Hub repos", "planned"),
                _step("d2net_weights", "download D2Net weights without relying on wget", "planned"),
            ],
            "env": {},
            "warnings": warnings,
        }

    root = _source_root(force=force, steps=steps)
    _ensure_submodules(root, steps)
    _ensure_torch_runtime(steps, force=force)
    _install_runtime(root, steps)
    _ensure_torch_runtime(steps, force=False, name="torch_runtime_verify")
    _install_optional_runtime(steps)
    _ensure_torch_hub_trust(steps)
    _ensure_model_weights(root, steps)
    warnings = _dir_checkpoint_warnings()
    os.environ["SFMAPI_HLOC_ROOT"] = str(root)
    os.environ.setdefault("SFMAPI_HLOC_PYTHON", sys.executable)
    return {
        "available": True,
        "provisioned": True,
        "steps": steps,
        "env": {
            "SFMAPI_HLOC_ROOT": str(root),
            "SFMAPI_HLOC_PYTHON": sys.executable,
            "TORCH_DEVICE": _torch_device(),
        },
        "warnings": warnings,
    }
