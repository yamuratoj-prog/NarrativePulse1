"""Интеграционные тесты полного цикла: загрузка -> анализ -> фидбэк -> пересчёт."""
from __future__ import annotations

from fastapi.testclient import TestClient


def _create(client: TestClient, text: str, author: str = "anna") -> dict:
    r = client.post("/api/documents", json={"title": "Тест", "text": text, "author_id": author})
    assert r.status_code == 201, r.text
    return r.json()


def test_health_and_ui(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok"}
    r = client.get("/")
    assert r.status_code == 200 and "NarrativePulse" in r.text


def test_document_analysis_cycle(client: TestClient, sample_text: str) -> None:
    doc = _create(client, sample_text)
    assert len(doc["segments"]) >= 5
    a = doc["analysis"]
    assert len(a["tension"]) == len(doc["segments"]) and all(0 <= v <= 1 for v in a["tension"])
    assert doc["issues"], "ожидаются замечания на синтетическом сценарии"
    prios = [i["priority"] for i in doc["issues"]]
    assert prios == sorted(prios, reverse=True)
    curve = client.get(f"/api/documents/{doc['id']}/curve").json()
    assert curve["tension"] == a["tension"]
    assert any(d["id"] == doc["id"] for d in client.get("/api/documents").json())
    assert client.post(f"/api/documents/{doc['id']}/analyze").status_code == 200
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.get(f"/api/documents/{doc['id']}").status_code == 404


def test_feedback_updates_model_and_thresholds(client: TestClient, sample_text: str) -> None:
    doc = _create(client, sample_text)
    issue = doc["issues"][0]
    r = client.post("/api/feedback", json={"issue_id": issue["id"], "action": "rejected"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "rejected" and body["model"]["n_seen"] == 1
    assert body["model"]["thresholds"][issue["type"]] > body["thresholds_before"][issue["type"]]
    updated = client.get(f"/api/documents/{doc['id']}").json()
    assert next(i for i in updated["issues"] if i["id"] == issue["id"])["status"] == "rejected"
    hist = client.get("/api/feedback/history/anna").json()
    assert len(hist["feedback"]) == 1 and hist["feedback"][0]["action"] == "rejected"


def test_edit_requires_text_and_unknown_issue(client: TestClient, sample_text: str) -> None:
    doc = _create(client, sample_text)
    iid = doc["issues"][0]["id"]
    assert client.post("/api/feedback", json={"issue_id": iid, "action": "edited"}).status_code == 422
    assert client.post("/api/feedback", json={"issue_id": 99999, "action": "accepted"}).status_code == 404
    assert client.post("/api/feedback", json={"issue_id": iid, "action": "bogus"}).status_code == 422
    ok = client.post("/api/feedback", json={"issue_id": iid, "action": "edited", "edited_text": "Коротко. Резко. Живо."})
    assert ok.status_code == 200 and ok.json()["model"]["profile"]["n_edits"] == 1.0


def test_validation_error_is_structured(client: TestClient) -> None:
    r = client.post("/api/documents", json={"text": "коротко"})
    assert r.status_code == 422 and r.json()["error"]["code"] == 422


def test_warmup_personalizes_ranking_and_rollback(client: TestClient, sample_text: str) -> None:
    w = client.post("/api/feedback/warmup", json={"author_id": "maria", "n_docs": 6}).json()
    assert w["samples"] > 20 and w["model"]["version"] > 0
    version = w["model"]["version"]
    doc = _create(client, sample_text, "maria")
    assert any(i["p_accept"] is not None and i["p_accept"] != 0.5 for i in doc["issues"])
    for issue in doc["issues"][:3]:
        client.post("/api/feedback", json={"issue_id": issue["id"], "action": "accepted"})
    rb = client.post("/api/feedback/rollback", json={"author_id": "maria", "version": version})
    assert rb.status_code == 200 and rb.json()["version"] == version
    assert client.post("/api/feedback/rollback", json={"author_id": "maria", "version": 99999}).status_code == 404


def test_reports_export(client: TestClient, sample_text: str) -> None:
    doc = _create(client, sample_text)
    html = client.get(f"/api/reports/document/{doc['id']}/html")
    assert html.status_code == 200 and "data:image/png;base64" in html.text
    md = client.get(f"/api/reports/document/{doc['id']}/md")
    assert md.status_code == 200 and "Отчёт NarrativePulse" in md.text
    assert client.get(f"/api/reports/document/{doc['id']}/json").json()["id"] == doc["id"]
    diag = client.get("/api/reports/diagnostics/anna").json()
    assert diag["author_id"] == "anna" and "thresholds" in diag
    exp = client.get("/api/reports/experiment", params={"train_docs": 4, "eval_docs": 3}).json()
    assert exp["trained_on"] > 0 and "learned_auc" in exp["after"]
