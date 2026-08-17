from typing import Literal, TypedDict
from pydantic import BaseModel, Field



class CostLineItem(BaseModel):
    """Single cost position (BKP line or Nachtrag)."""

    code: str = Field(description="BKP code or Nachtrag ID, e.g. 'BKP 2', 'NT-2025-07'")
    label: str = Field(description="Human-readable label, e.g. 'Gebäude', 'Pfähle Nachtrag'")
    soll: float | None = Field(default=None, description="Planned budget (Tsd. CHF)")
    forecast: float | None = Field(default=None, description="Current forecast (Tsd. CHF)")
    ist: float | None = Field(default=None, description="Actual cost (Tsd. CHF)")
    delta: float | None = Field(default=None, description="Deviation from budget (Tsd. CHF)")
    status: Literal["green", "yellow", "red"] = "green"
    comment: str | None = None


class MilestoneItem(BaseModel):
    """Single project milestone with schedule tracking."""

    name: str
    soll_date: str | None = Field(default=None, description="Planned date")
    forecast_date: str | None = Field(default=None, description="Current forecast date")
    ist_date: str | None = Field(default=None, description="Actual completion date")
    delay_info: str | None = Field(default=None, description="Delay description, e.g. '+10 KW'")
    status: Literal["green", "yellow", "red"] = "green"


class QualityItem(BaseModel):
    """Quality / defect / acceptance item."""

    id: str = Field(description="Item ID, e.g. 'KR-09', 'M-EL-01'")
    category: str = Field(description="Category, e.g. 'Mangel', 'Abnahme', 'QS'")
    title: str
    status: Literal["open", "in_progress", "resolved", "critical"]
    responsible: str | None = None
    deadline: str | None = None
    comment: str | None = None


class RiskItem(BaseModel):
    """Risk or conflict register entry."""

    id: str = Field(description="Risk ID, e.g. 'KR-01'")
    theme: str
    description: str
    severity: Literal["low", "medium", "high", "critical"]
    linked_docs: list[str] = Field(default_factory=list)



class FileData(TypedDict):
    name: str
    mimeType: str
    contentBlock: str
