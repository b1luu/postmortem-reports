import json
import logging
import sqlite3
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.db import (
    check,
    create_pending_report,
    get_report,
    init_db,
    list_recent_reports,
    mark_failed,
    mark_interrupted,
    save_report,
)
from app.graph import graph

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"

app = FastAPI(title="Incident Postmortem Generator")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("postmortem.api")
STATIC_DIR = Path(__file__).with_name("static")
INDEX_HTML = STATIC_DIR / "index.html"
MAX_BODY_BYTES = 1_000_000
MAX_RUNS = 100
INTERRUPTED = "The server restarted while this analysis was running. Submit it again."


class LimitBodySize:
    """Stop reading a request once it passes MAX_BODY_BYTES, and answer 413."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        size = 0

        async def limited_receive():
            nonlocal size
            too_big = declared.isdigit() and int(declared) > MAX_BODY_BYTES
            if not too_big:
                message = await receive()
                # Content-Length can be missing, so count what arrives too.
                size += len(message.get("body", b""))
                too_big = size > MAX_BODY_BYTES
            if too_big:
                raise HTTPException(413, f"input is larger than {MAX_BODY_BYTES} bytes")
            return message

        await self.app(scope, limited_receive, send)


app.add_middleware(LimitBodySize)


class AnalyzeRequest(BaseModel):
    raw_input: str | dict[str, Any] | list[Any]


@app.on_event("startup")
def _startup() -> None:
    init_db()
    # Analysis runs inside this process, so a run that is still pending has died.
    interrupted = mark_interrupted(INTERRUPTED)
    if interrupted:
        logger.warning("marked_interrupted count=%d", interrupted)


@app.get("/healthz")
def healthz() -> dict:
    try:
        check()
    except sqlite3.Error:
        raise HTTPException(503, "database unavailable") from None
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


def _run_analysis(report_id: str, raw_input: Any) -> None:
    try:
        final_state = graph.invoke(
            {"raw_input": raw_input},
            config={"run_name": f"postmortem:{report_id}"},
        )
        save_report(report_id, final_state, status="ready")
        logger.info(
            "analyze_complete id=%s review_passed=%s node_status=%s",
            report_id,
            final_state.get("review_passed"),
            final_state.get("node_status", {}),
        )
    except Exception as exc:
        logger.exception("analyze_failed id=%s", report_id)
        mark_failed(report_id, f"{type(exc).__name__}: {exc}")


@app.post("/analyze", status_code=202)
def analyze(req: AnalyzeRequest, background: BackgroundTasks) -> dict:
    report_id = uuid.uuid4().hex
    create_pending_report(report_id, req.raw_input)
    background.add_task(_run_analysis, report_id, req.raw_input)
    return {"id": report_id, "status": "pending"}


@app.get("/api/samples")
def samples() -> list[dict]:
    out: list[dict] = []
    if not SAMPLES_DIR.exists():
        return out
    for path in sorted(SAMPLES_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        out.append(
            {
                "id": data.get("id", path.stem),
                "title": data.get("title", path.stem),
                "description": data.get("description", ""),
                "raw_input": data.get("raw_input", ""),
            }
        )
    return out


@app.get("/api/runs")
def runs(limit: Annotated[int, Query(ge=1, le=MAX_RUNS)] = 20) -> list[dict]:
    rows = list_recent_reports(limit=limit)
    out: list[dict] = []
    for row in rows:
        try:
            node_status = json.loads(row.get("node_status") or "{}")
        except (TypeError, ValueError):
            node_status = {}
        out.append(
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "status": row.get("status") or "pending",
                "review_passed": bool(row.get("review_passed")),
                "snippet": (row.get("snippet") or "").strip(),
                "node_status": node_status,
            }
        )
    return out


@app.get("/report/{report_id}")
def report(report_id: str) -> dict:
    row = get_report(report_id)
    if not row:
        raise HTTPException(404, "report not found")

    node_status_raw = row.get("node_status")
    try:
        node_status = json.loads(node_status_raw) if node_status_raw else {}
    except (TypeError, ValueError):
        node_status = {}

    try:
        state = json.loads(row.get("state_json") or "{}")
    except (TypeError, ValueError):
        state = {}

    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "status": row.get("status") or "ready",
        "review_passed": bool(row.get("review_passed")),
        "report_markdown": row.get("report_markdown") or "",
        "node_status": node_status,
        "durations": state.get("durations") or {},
        "inflection_points": state.get("inflection_points") or {},
        "inflection_event_ids": state.get("inflection_event_ids") or {},
        "incident": state.get("incident") or {},
        "root_cause_evidence": state.get("root_cause_evidence") or [],
        "root_cause_analysis": state.get("root_cause_analysis") or {},
        "contributing_factor_details": state.get("contributing_factor_details") or [],
        "parse_coverage": state.get("parse_coverage") or {},
        "review_issues": state.get("review_issues") or [],
        "review_blockers": state.get("review_blockers") or [],
        "error": row.get("error"),
    }
