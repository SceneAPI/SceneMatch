from __future__ import annotations

from fastapi.testclient import TestClient

from sceneapi_match.vismatch.container_service import PROTOCOL, app


def test_container_service_health_version_and_execute() -> None:
    client = TestClient(app)

    assert client.get("/healthz").json() == {"status": "ok"}
    version = client.get("/version").json()
    assert version["protocol"] == PROTOCOL
    assert version["protocol_version"] == "1.0"
    assert version["plugin_id"] == "vismatch"

    response = client.post(
        "/execute",
        json={
            "protocol": PROTOCOL,
            "protocol_version": "1.0",
            "action_id": "vismatch.list_models",
            "inputs": {},
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "succeeded"
    assert body["outputs"]["default_model"] == "xfeat"
