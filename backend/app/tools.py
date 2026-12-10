from typing import Any, Type

from pydantic import BaseModel, Field, ValidationError

from .model import VehicleIDS
from .repository import AlertRepository


class ToolError(Exception):
    pass


class AlertInput(BaseModel):
    alert_id: str = Field(pattern=r"^ALT-\d{4}$")


class HistoryInput(AlertInput):
    limit: int = Field(default=5, ge=1, le=8)
    same_weather: bool = True


INPUT_MODELS: dict[str, Type[BaseModel]] = {
    "inspect_alert": AlertInput,
    "classify_alert": AlertInput,
    "search_similar_events": HistoryInput,
}

GEMINI_TOOL_DECLARATIONS = [
    {
        "name": "inspect_alert",
        "description": "Read the complete telemetry for one alert. Call this before assessing it.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"alert_id": {"type": "STRING", "description": "Alert ID such as ALT-0001"}},
            "required": ["alert_id"],
        },
    },
    {
        "name": "classify_alert",
        "description": "Run the existing V2V Random Forest IDS with its original scaler and feature order.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"alert_id": {"type": "STRING", "description": "Alert ID such as ALT-0001"}},
            "required": ["alert_id"],
        },
    },
    {
        "name": "search_similar_events",
        "description": "Find similar labelled historical events using distance in the original scaled feature space.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "alert_id": {"type": "STRING"},
                "limit": {"type": "INTEGER", "minimum": 1, "maximum": 8, "default": 5},
                "same_weather": {"type": "BOOLEAN", "default": True},
            },
            "required": ["alert_id"],
        },
    },
]


class ToolService:
    def __init__(self, repository: AlertRepository, ids: VehicleIDS):
        self.repository = repository
        self.ids = ids

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        input_model = INPUT_MODELS.get(name)
        if input_model is None:
            raise ToolError(f"Tool not allowed: {name}")
        try:
            validated = input_model.model_validate(arguments or {})
            if name == "inspect_alert":
                return self.repository.get_alert(validated.alert_id)
            if name == "classify_alert":
                alert = self.repository.get_alert(validated.alert_id)
                return {"alert_id": validated.alert_id, **self.ids.predict(alert)}
            if name == "search_similar_events":
                history = HistoryInput.model_validate(arguments or {})
                return self.repository.search_similar(
                    history.alert_id,
                    limit=history.limit,
                    same_weather=history.same_weather,
                )
        except (ValidationError, KeyError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        raise ToolError(f"Tool not allowed: {name}")
