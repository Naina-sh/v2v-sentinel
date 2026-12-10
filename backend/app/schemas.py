from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class Alert(BaseModel):
    alert_id: str = Field(pattern=r"^ALT-\d{4}$")
    event_ref: str
    vehicle_type: Literal["Ambulance", "Bike", "Car", "Truck"]
    priority: int
    pos_x: float
    pos_y: float
    weather: Literal["Clear", "Fog", "Rain"]
    speed: float
    brake: int
    acc: float
    delay: float
    msg_rate: float
    duplicate: int
    queue_reason: str


class InvestigationRequest(BaseModel):
    alert_id: str = Field(pattern=r"^ALT-\d{4}$")


class Assessment(BaseModel):
    """Validated structure required from Gemini, separate from tool evidence."""

    alert_id: str = Field(pattern=r"^ALT-\d{4}$")
    risk_level: RiskLevel
    attack_likely: bool
    confidence: float = Field(ge=0, le=1)
    summary: str = Field(min_length=20, max_length=800)
    key_findings: list[str] = Field(min_length=2, max_length=5)
    recommended_actions: list[str] = Field(min_length=1, max_length=4)

    @field_validator("key_findings", "recommended_actions")
    @classmethod
    def validate_items(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items]
        if any(not item or len(item) > 500 for item in cleaned):
            raise ValueError("List items must be non-empty and at most 500 characters")
        return cleaned


class Investigation(BaseModel):
    investigation_id: str
    alert_id: str
    status: Literal["awaiting_approval"] = "awaiting_approval"
    assessment: Assessment
    evidence: dict[str, Any]
    report_markdown: str
    trace_id: str
    total_latency_ms: int
    token_usage: dict[str, int]
    created_at: str


class ReportDecision(BaseModel):
    investigation_id: str = Field(min_length=8, max_length=80)
    decision: Literal["approved", "rejected"]
