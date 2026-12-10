import asyncio
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .agent import SentinelAgent
from .model import VehicleIDS
from .repository import AlertRepository
from .schemas import Alert, Investigation, InvestigationRequest, ReportDecision
from .tools import ToolService


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

ids = VehicleIDS(PROJECT_ROOT)
repository = AlertRepository(PROJECT_ROOT, ids)
tool_service = ToolService(repository, ids)
agent = SentinelAgent(tool_service)

app = FastAPI(title="V2V Sentinel", version="1.0.0")
origins = [origin.strip() for origin in os.getenv("FRONTEND_URL", "http://localhost:5173").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

pending_investigations: dict[str, Investigation] = {}
report_lock = asyncio.Lock()
REPORTS_FILE = Path(os.getenv("SENTINEL_REPORT_FILE", str(Path(__file__).resolve().parents[1] / "data" / "reports.jsonl")))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_ready": True,
        "gemini_configured": agent.configured,
        "alert_count": len(repository.list_alerts()),
    }


@app.get("/api/alerts", response_model=list[Alert])
def alerts() -> list[Alert]:
    return repository.list_alerts()


@app.post("/api/investigations/stream")
async def investigate(payload: InvestigationRequest) -> StreamingResponse:
    if not agent.configured:
        raise HTTPException(status_code=503, detail="Set GEMINI_API_KEY on the backend before starting an investigation.")

    async def events():
        async for event in agent.investigate(payload.alert_id):
            if event["type"] == "complete":
                investigation = Investigation.model_validate(event["investigation"])
                pending_investigations[investigation.investigation_id] = investigation
            yield f"data: {json.dumps(event, separators=(',', ':'))}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/reports/decision")
async def decide_report(decision: ReportDecision) -> dict[str, Any]:
    async with report_lock:
        investigation = pending_investigations.get(decision.investigation_id)
        if investigation is None:
            raise HTTPException(status_code=404, detail="This investigation is no longer awaiting approval. Run it again.")

        if decision.decision == "rejected":
            pending_investigations.pop(decision.investigation_id, None)
            return {"status": "rejected", "message": "Draft discarded. No incident report was saved."}

        incident_id = f"INC-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        record = {
            "incident_id": incident_id,
            "approved_at": datetime.now(timezone.utc).isoformat(),
            "human_decision": "approved",
            **investigation.model_dump(),
        }
        REPORTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with REPORTS_FILE.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        pending_investigations.pop(decision.investigation_id, None)
        return {"status": "approved", "incident_id": incident_id, "report": record}


# In production the same FastAPI service serves the built React app.
DIST_DIR = PROJECT_ROOT / "vehicle-ui" / "dist"
if DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=DIST_DIR / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend(full_path: str) -> FileResponse:
        requested = (DIST_DIR / full_path).resolve()
        if requested.is_file() and DIST_DIR.resolve() in requested.parents:
            return FileResponse(requested)
        return FileResponse(DIST_DIR / "index.html")
