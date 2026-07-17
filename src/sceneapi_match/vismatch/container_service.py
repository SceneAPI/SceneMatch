from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from . import __version__
from .backend import VismatchBackend
from .plugin import manifest

PROTOCOL = "sfmapi-plugin-http-v1"
PROTOCOL_VERSION = "1.0"

backend = VismatchBackend()
app = FastAPI(title="sfmapi Vismatch plugin service")


def _workspace_from_payload(payload: dict[str, Any]) -> Path:
    mounts = payload.get("mounts") if isinstance(payload.get("mounts"), dict) else {}
    work = mounts.get("work") if isinstance(mounts.get("work"), dict) else {}
    host_path = work.get("host_path") or work.get("container_path")
    if host_path:
        path = Path(str(host_path))
    else:
        path = Path(os.environ.get("SFMAPI_PLUGIN_WORKDIR", "/tmp/sfmapi-vismatch-work"))
    path.mkdir(parents=True, exist_ok=True)
    return path


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/version")
def service_version() -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "protocol_version": PROTOCOL_VERSION,
        "plugin_id": manifest["plugin_id"],
        "package_version": __version__,
        "backend": backend.runtime_versions(),
    }


@app.get("/capabilities")
def capabilities() -> dict[str, Any]:
    return {"capabilities": sorted(backend.capabilities())}


@app.get("/actions")
def actions() -> dict[str, Any]:
    return {"items": backend.list_backend_actions(include_schemas=True)}


@app.post("/actions/{action_id}:validate")
def validate_action(action_id: str, body: dict[str, Any]) -> dict[str, Any]:
    return backend.validate_backend_action(action_id, dict(body or {}))


@app.post("/actions/{action_id}:run")
def run_action(action_id: str, body: dict[str, Any]) -> dict[str, Any]:
    try:
        result = backend.run_backend_action(action_id, dict(body or {}))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "succeeded", "outputs": result}


@app.post("/execute")
def execute(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("protocol") not in (None, PROTOCOL):
        return {
            "status": "failed",
            "error": {
                "code": "protocol_mismatch",
                "message": f"expected {PROTOCOL}",
                "target": "/execute",
            },
        }
    action_id = str(payload.get("action_id") or "")
    if not action_id:
        return {
            "status": "failed",
            "error": {
                "code": "missing_action_id",
                "message": "action_id is required",
                "target": "/execute",
            },
        }
    try:
        result = backend.run_backend_action(
            action_id,
            dict(payload.get("inputs") or {}),
            workspace=_workspace_from_payload(payload),
        )
    except Exception as exc:
        return {
            "status": "failed",
            "error": {
                "code": type(exc).__name__,
                "message": str(exc),
                "target": "/execute",
            },
            "outputs": {},
        }
    return {"status": "succeeded", "outputs": result, "artifacts": [], "logs": {}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.environ.get("SFMAPI_VISMATCH_SERVICE_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SFMAPI_VISMATCH_SERVICE_PORT", "8097")),
    )
    args = parser.parse_args(argv)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
