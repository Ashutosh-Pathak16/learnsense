import importlib
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TEST_KEY = "test-learnsense-access-key-123"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_learnsense.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("TRAIN_ACCESS_KEY", TEST_KEY)

    if "backend.main" in sys.modules:
        backend_main = importlib.reload(sys.modules["backend.main"])
    else:
        import backend.main as backend_main

    backend_main.Base.metadata.drop_all(bind=backend_main.engine)
    backend_main.Base.metadata.create_all(bind=backend_main.engine)

    with TestClient(backend_main.app) as test_client:
        yield test_client, backend_main

    backend_main.engine.dispose()


def test_health_check(client):
    test_client, _ = client
    resp = test_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("post", "/api/sessions/start", {"subject_name": "Math"}),
        ("post", "/api/sessions/1/end", None),
        (
            "post",
            "/api/metrics/log",
            {
                "session_id": 1,
                "total_faces": 2,
                "attentive_count": 2,
                "distracted_count": 0,
                "sleeping_count": 0,
                "avg_attention_score": 100.0,
            },
        ),
        ("get", "/api/metrics/latest", None),
        ("get", "/api/sessions/1/summary", None),
    ],
)
def test_protected_routes_reject_missing_or_invalid_key(client, method, path, payload):
    test_client, _ = client
    request_fn = getattr(test_client, method)

    kwargs = {}
    if method == "post" and payload is not None:
        kwargs["json"] = payload

    missing_resp = request_fn(path, **kwargs)
    assert missing_resp.status_code == 401

    bad_resp = request_fn(path, headers={"X-Train-Key": "wrong-key"}, **kwargs)
    assert bad_resp.status_code == 401


def test_session_lifecycle_metrics_and_summary(client):
    test_client, _ = client
    headers = {"X-Train-Key": TEST_KEY}

    start_resp = test_client.post(
        "/api/sessions/start",
        json={"subject_name": "Period 1 - Algebra"},
        headers=headers,
    )
    assert start_resp.status_code == 200
    created = start_resp.json()
    session_id = created["session_id"]
    assert created["subject_name"] == "Period 1 - Algebra"
    assert created["is_active"] is True
    assert created["ended_at"] is None

    payload_1 = {
        "session_id": session_id,
        "total_faces": 4,
        "attentive_count": 3,
        "distracted_count": 1,
        "sleeping_count": 0,
        "avg_attention_score": 82.5,
    }
    log_resp_1 = test_client.post("/api/metrics/log", json=payload_1, headers=headers)
    assert log_resp_1.status_code == 200
    assert log_resp_1.json()["session_id"] == session_id

    payload_2 = {
        "session_id": session_id,
        "total_faces": 4,
        "attentive_count": 2,
        "distracted_count": 1,
        "sleeping_count": 1,
        "avg_attention_score": 60.0,
    }
    log_resp_2 = test_client.post("/api/metrics/log", json=payload_2, headers=headers)
    assert log_resp_2.status_code == 200

    latest_resp = test_client.get("/api/metrics/latest?limit=10", headers=headers)
    assert latest_resp.status_code == 200
    latest_rows = latest_resp.json()
    assert len(latest_rows) == 2
    assert latest_rows[0]["avg_attention_score"] == 82.5
    assert latest_rows[1]["avg_attention_score"] == 60.0

    summary_resp = test_client.get(f"/api/sessions/{session_id}/summary", headers=headers)
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["total_samples"] == 2
    assert summary["total_attentive_events"] == 5
    assert summary["total_distracted_events"] == 2
    assert summary["total_sleeping_events"] == 1
    assert summary["avg_attention_score"] == 71.25

    end_resp = test_client.post(f"/api/sessions/{session_id}/end", headers=headers)
    assert end_resp.status_code == 200
    ended = end_resp.json()
    assert ended["is_active"] is False
    assert ended["ended_at"] is not None


def test_missing_session_returns_404(client):
    test_client, _ = client
    headers = {"X-Train-Key": TEST_KEY}

    end_resp = test_client.post("/api/sessions/999/end", headers=headers)
    assert end_resp.status_code == 404

    log_resp = test_client.post(
        "/api/metrics/log",
        json={
            "session_id": 999,
            "total_faces": 1,
            "attentive_count": 1,
            "distracted_count": 0,
            "sleeping_count": 0,
            "avg_attention_score": 100.0,
        },
        headers=headers,
    )
    assert log_resp.status_code == 404

    summary_resp = test_client.get("/api/sessions/999/summary", headers=headers)
    assert summary_resp.status_code == 404