import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class InvestigationTrace:
    """Small, dependency-free observability trace stored as one JSONL record."""

    def __init__(self):
        self.trace_id = f"trc_{uuid.uuid4().hex[:12]}"
        self.started = time.perf_counter()
        self.events: list[dict[str, Any]] = []
        self.token_usage = {"prompt": 0, "candidates": 0, "total": 0}

    @property
    def latency_ms(self) -> int:
        return round((time.perf_counter() - self.started) * 1000)

    def add(self, kind: str, **payload: Any) -> None:
        self.events.append(
            {
                "kind": kind,
                "at": datetime.now(timezone.utc).isoformat(),
                "elapsed_ms": self.latency_ms,
                **payload,
            }
        )

    def record_llm(self, phase: str, model: str, latency_ms: int, response: Any = None) -> None:
        usage = getattr(response, "usage_metadata", None) if response is not None else None
        tokens = {
            "prompt": int(getattr(usage, "prompt_token_count", 0) or 0),
            "candidates": int(getattr(usage, "candidates_token_count", 0) or 0),
            "total": int(getattr(usage, "total_token_count", 0) or 0),
        }
        for key in self.token_usage:
            self.token_usage[key] += tokens[key]
        self.add("llm_call", phase=phase, model=model, latency_ms=latency_ms, tokens=tokens)

    def record_tool(self, name: str, arguments: dict[str, Any], result: dict[str, Any], latency_ms: int) -> None:
        self.add("tool_execution", name=name, arguments=arguments, result=result, latency_ms=latency_ms)

    def finish(self, status: str) -> None:
        self.add("finished", status=status)
        configured = os.getenv("SENTINEL_TRACE_FILE")
        path = Path(configured) if configured else Path(__file__).resolve().parents[1] / "data" / "traces.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "trace_id": self.trace_id,
            "status": status,
            "total_latency_ms": self.latency_ms,
            "token_usage": self.token_usage,
            "events": self.events,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
