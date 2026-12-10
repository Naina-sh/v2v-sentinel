import asyncio
from types import SimpleNamespace
from typing import Any

from google.genai import types

from backend.app.agent import SentinelAgent
from backend.app.schemas import Assessment
from backend.app.tools import ToolService


class FakeModels:
    def __init__(self, gather_tools: bool = True):
        self.gather_tools = gather_tools
        self.generate_calls = 0

    async def generate_content(self, *, model: str, contents: Any, config: types.GenerateContentConfig):
        self.generate_calls += 1
        if config.tools:
            if not self.gather_tools:
                return SimpleNamespace(candidates=[SimpleNamespace(content=None)], function_calls=[], usage_metadata=None)
            calls = [
                types.FunctionCall(name="inspect_alert", args={"alert_id": "ALT-0001"}),
                types.FunctionCall(name="classify_alert", args={"alert_id": "ALT-0001"}),
                types.FunctionCall(name="search_similar_events", args={"alert_id": "ALT-0001", "limit": 3}),
            ]
            content = types.Content(role="model", parts=[types.Part(function_call=call) for call in calls])
            return SimpleNamespace(candidates=[SimpleNamespace(content=content)], function_calls=calls, usage_metadata=None)

        assessment = Assessment(
            alert_id="ALT-0001",
            risk_level="HIGH",
            attack_likely=True,
            confidence=0.92,
            summary="The alert has strong ML and historical evidence of suspicious V2V behaviour.",
            key_findings=["The model returned a high attack score", "Similar events provide supporting context"],
            recommended_actions=["A human should review and quarantine the sender if confirmed"],
        )
        return SimpleNamespace(candidates=[SimpleNamespace(content=None)], function_calls=[], parsed=assessment, usage_metadata=None)

    async def generate_content_stream(self, *, model: str, contents: Any, config: types.GenerateContentConfig):
        async def chunks():
            yield SimpleNamespace(text="## Incident summary\n\nSuspicious V2V telemetry requires review. ", usage_metadata=None)
            yield SimpleNamespace(text="## Evidence\n\nThe ML model and historical neighbours support further investigation. ", usage_metadata=None)
            yield SimpleNamespace(text="## Risk judgement\n\nHigh risk. ## Recommended response\n\nHuman review. ## Limitations\n\nHistorical simulation data only. Human approval is required before this report is saved.", usage_metadata=None)
        return chunks()


def fake_client(gather_tools: bool = True):
    models = FakeModels(gather_tools)
    return SimpleNamespace(aio=SimpleNamespace(models=models)), models


def collect(agent: SentinelAgent):
    async def run():
        return [event async for event in agent.investigate("ALT-0001")]
    return asyncio.run(run())


def test_complete_agent_flow_streams_and_validates(tools: ToolService, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SENTINEL_TRACE_FILE", str(tmp_path / "traces.jsonl"))
    client, _ = fake_client()
    events = collect(SentinelAgent(tools, client=client))
    assert [event["name"] for event in events if event["type"] == "tool_result"] == [
        "inspect_alert", "classify_alert", "search_similar_events"
    ]
    assert sum(event["type"] == "report_chunk" for event in events) == 3
    complete = next(event for event in events if event["type"] == "complete")
    assert complete["investigation"]["assessment"]["risk_level"] == "HIGH"
    assert complete["investigation"]["evidence"]["classify_alert"]["alert_id"] == "ALT-0001"
    assert not any(event["type"] == "error" for event in events)


def test_step_limit_stops_agent_without_assessment(tools: ToolService, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SENTINEL_TRACE_FILE", str(tmp_path / "traces.jsonl"))
    client, models = fake_client(gather_tools=False)
    events = collect(SentinelAgent(tools, client=client, max_steps=2))
    assert models.generate_calls == 2
    assert events[-1]["type"] == "error"
    assert "2-step limit" in events[-1]["message"]
    assert not any(event["type"] == "complete" for event in events)
