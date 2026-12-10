import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main
from backend.app.schemas import Assessment, Investigation


client = TestClient(main.app)


def make_investigation() -> Investigation:
    return Investigation(
        investigation_id="inv_testapproval",
        alert_id="ALT-0001",
        assessment=Assessment(
            alert_id="ALT-0001",
            risk_level="HIGH",
            attack_likely=True,
            confidence=0.9,
            summary="A sufficiently long test summary based on validated tool evidence.",
            key_findings=["ML score is high", "Historical neighbours are attacks"],
            recommended_actions=["Review the sender"],
        ),
        evidence={"classify_alert": {"attack_score": 0.99}},
        report_markdown="## Incident summary\n\nThis is a test report with enough detail for validation.",
        trace_id="trc_testapproval",
        total_latency_ms=100,
        token_usage={"prompt": 10, "candidates": 5, "total": 15},
        created_at="2026-01-01T00:00:00+00:00",
    )


def test_health_and_alert_contract() -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["model_ready"] is True
    alerts = client.get("/api/alerts")
    assert alerts.status_code == 200
    assert len(alerts.json()) == 8
    assert "attack" not in alerts.json()[0]


def test_alert_id_input_validation() -> None:
    response = client.post("/api/investigations/stream", json={"alert_id": "bad input"})
    assert response.status_code == 422


def test_rejection_does_not_write_report(tmp_path: Path, monkeypatch) -> None:
    report_file = tmp_path / "reports.jsonl"
    monkeypatch.setattr(main, "REPORTS_FILE", report_file)
    investigation = make_investigation()
    main.pending_investigations[investigation.investigation_id] = investigation
    response = client.post("/api/reports/decision", json={"investigation_id": investigation.investigation_id, "decision": "rejected"})
    assert response.status_code == 200
    assert response.json()["status"] == "rejected"
    assert not report_file.exists()


def test_approval_persists_once(tmp_path: Path, monkeypatch) -> None:
    report_file = tmp_path / "reports.jsonl"
    monkeypatch.setattr(main, "REPORTS_FILE", report_file)
    investigation = make_investigation()
    main.pending_investigations[investigation.investigation_id] = investigation
    payload = {"investigation_id": investigation.investigation_id, "decision": "approved"}
    response = client.post("/api/reports/decision", json=payload)
    assert response.status_code == 200
    assert response.json()["incident_id"].startswith("INC-")
    record = json.loads(report_file.read_text(encoding="utf-8").strip())
    assert record["human_decision"] == "approved"
    assert client.post("/api/reports/decision", json=payload).status_code == 404
