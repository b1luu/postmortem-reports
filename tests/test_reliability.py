"""Restarts, bad parameters, oversized input and health."""

import time
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app import db, main
from app.graph import graph


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    db.init_db()
    with TestClient(main.app) as test_client:
        yield test_client


def test_startup_fails_runs_left_pending_and_leaves_finished_ones(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    db.init_db()
    for report_id in ("interrupted", "finished", "broken"):
        db.create_pending_report(report_id, "x")
    db.save_report("finished", {"report_markdown": "# ok", "review_passed": True})
    db.mark_failed("broken", "ValueError: original reason")

    with TestClient(main.app) as client:
        interrupted = client.get("/report/interrupted").json()
        assert interrupted["status"] == "failed"
        assert "restarted" in interrupted["error"]
        finished = client.get("/report/finished").json()
        assert (finished["status"], finished["error"]) == ("ready", None)
        assert client.get("/report/broken").json()["error"] == "ValueError: original reason"


def test_mark_interrupted_reports_how_many(client):
    assert db.mark_interrupted("why") == 0
    db.create_pending_report("a", "x")
    db.create_pending_report("b", "x")
    assert db.mark_interrupted("why") == 2


@pytest.mark.parametrize("limit", [-1, 0, 101, "abc"])
def test_runs_limit_out_of_range_is_rejected(client, limit):
    assert client.get(f"/api/runs?limit={limit}").status_code == 422


def test_runs_limit_bounds_and_default(client):
    for i in range(105):
        db.create_pending_report(f"r{i}", "x")
    assert len(client.get("/api/runs?limit=1").json()) == 1
    assert len(client.get("/api/runs?limit=100").json()) == 100
    assert len(client.get("/api/runs").json()) == 20


def _body(size):
    shell = b'{"raw_input": ""}'
    return shell[:-2] + b"x" * (size - len(shell)) + shell[-2:]


@pytest.fixture
def small_cap(monkeypatch):
    monkeypatch.setattr(main, "MAX_BODY_BYTES", 1000)


@pytest.mark.parametrize("size, status", [(1000, 202), (1001, 413)])
@pytest.mark.parametrize("chunked", [False, True], ids=["content-length", "chunked"])
def test_input_over_the_cap_is_rejected(client, small_cap, size, status, chunked):
    body = _body(size)
    # A generator is sent without Content-Length, so only counting bytes catches it.
    content = (body[i : i + 100] for i in range(0, size, 100)) if chunked else body
    response = client.post(
        "/analyze", content=content, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == status
    assert len(client.get("/api/runs").json()) == (1 if status == 202 else 0)
    if status == 413:
        assert "1000 bytes" in response.json()["detail"]


def test_declared_size_is_rejected_before_the_body_is_read(client, small_cap):
    def body():
        raise AssertionError("body was read")
        yield b""

    response = client.post("/analyze", content=body(), headers={"Content-Length": "1001"})
    assert response.status_code == 413


def test_default_cap_is_one_megabyte():
    assert main.MAX_BODY_BYTES == 1_000_000


def test_health(client, monkeypatch, tmp_path):
    assert client.get("/healthz").json() == {"status": "ok"}
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "missing-dir" / "x.db"))
    response = client.get("/healthz")
    assert response.status_code == 503
    assert response.json()["detail"] == "database unavailable"


def test_large_logs_do_not_blow_up():
    """6000 lines took over 15 seconds when each check compared every pair of events."""
    start = datetime(2026, 5, 1)
    lines = [
        f"{start + timedelta(seconds=i):%Y-%m-%dT%H:%M:%SZ} [svc-{i % 20}] "
        + (f"INFO deploy v1.{i} complete" if i < 3000 else f"ERROR request req_{i} failed")
        for i in range(6000)
    ]
    began = time.perf_counter()
    out = graph.invoke({"raw_input": "\n".join(lines)})
    assert out["review_passed"] is True
    assert time.perf_counter() - began < 10


@pytest.mark.parametrize("unit", ["a-", "error not "], ids=["hyphens", "negations"])
def test_one_very_long_line_does_not_hang(unit):
    """A regex that backtracks holds the GIL, so it would freeze the whole server."""
    raw = "2026-05-01T10:00:00Z [a] ERROR " + unit * (100_000 // len(unit)) + "x"
    began = time.perf_counter()
    graph.invoke({"raw_input": raw})
    assert time.perf_counter() - began < 10
