"""Project dashboard tool.

LangGraph routed `show_project_dashboard` around the normal ToolNode into a
dedicated `project_dashboard_node` graph node (gather -> LLM extract -> build
payload) because a tool function couldn't run that multi-step chain itself. ADK
tools are just async Python functions, so the whole chain collapses into one
tool — no subgraph/routing indirection needed.
"""

import asyncio
import json
from datetime import date
from typing import Literal

from firebase_admin import firestore
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from google.cloud.firestore_v1.vector import Vector
from google.adk.tools.tool_context import ToolContext
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from .types import CostLineItem, MilestoneItem, QualityItem, RiskItem
from common.access import _embed_query, check_project_access
from common.env import FIREBASE_PROJECT_ID, VERTEX_LOCATION

# ---------------------------------------------------------------------------
# Dashboard input schema
# ---------------------------------------------------------------------------

class ProjectDashboardInput(BaseModel):
    project_name: str
    project_id_label: str | None = Field(default=None, description="Internal project number, e.g. 'PRO-ROS-2024-018'")
    report_date: str = Field(description="Report date, e.g. '01.08.2026'")
    overall_status: Literal["green", "yellow", "red"]
    overall_summary: str = Field(description="1-3 sentence executive summary of project health")

    budget_total: float | None = Field(default=None, description="Total planned budget (Tsd. CHF)")
    forecast_total: float | None = Field(default=None, description="Total forecast (Tsd. CHF)")
    currency: str = "CHF"
    cost_items: list[CostLineItem] = Field(default_factory=list)
    nachtrag_items: list[CostLineItem] = Field(default_factory=list)

    milestones: list[MilestoneItem] = Field(default_factory=list)
    schedule_summary: str | None = None

    quality_items: list[QualityItem] = Field(default_factory=list)
    quality_summary: str | None = None

    risk_items: list[RiskItem] = Field(default_factory=list)


def _build_dashboard_payload(inp: ProjectDashboardInput) -> dict:
    return {
        "project_name": inp.project_name,
        "project_id_label": inp.project_id_label,
        "report_date": inp.report_date,
        "overall_status": inp.overall_status,
        "overall_summary": inp.overall_summary,
        "budget_total": inp.budget_total,
        "forecast_total": inp.forecast_total,
        "currency": inp.currency,
        "cost_items": [c.model_dump() for c in inp.cost_items],
        "nachtrag_items": [n.model_dump() for n in inp.nachtrag_items],
        "milestones": [m.model_dump() for m in inp.milestones],
        "schedule_summary": inp.schedule_summary,
        "quality_items": [q.model_dump() for q in inp.quality_items],
        "quality_summary": inp.quality_summary,
        "risk_items": [r.model_dump() for r in inp.risk_items],
    }


# ---------------------------------------------------------------------------
# Data gathering
# ---------------------------------------------------------------------------

_DASHBOARD_QUERIES = [
    ("costs", "Kosten Budget BKP Nachträge Kostenkontrolle Abrechnung"),
    ("schedule", "Terminplan Meilensteine Bauprogramm Verzug Termine Zeitplan"),
    ("quality", "Mängel Qualität Abnahme Mängelliste QS Prüfung"),
    ("risks", "Risiken Konflikte Probleme Bedenken Reklamation"),
]


async def _gather_impl(project_id: str, uid: str, user_role: str) -> str:
    """Fetch KB results + tasks + files for a project."""
    db = firestore.client()
    query_vectors = await asyncio.gather(*[_embed_query(q) for _, q in _DASHBOARD_QUERIES])

    kb_ref = db.collection("projects").document(project_id).collection("knowledgebase")

    def run_kb_search(query_vector):
        role_q = kb_ref.where(
            "metadata.roleAllowedRead", "array_contains", user_role
        ).find_nearest(
            vector_field="embedding",
            query_vector=Vector(query_vector),
            limit=5,
            distance_measure=DistanceMeasure.COSINE,
        )
        user_q = kb_ref.where(
            "metadata.userAllowedRead", "array_contains", uid
        ).find_nearest(
            vector_field="embedding",
            query_vector=Vector(query_vector),
            limit=5,
            distance_measure=DistanceMeasure.COSINE,
        )
        seen: set[str] = set()
        merged = []
        for doc in [*role_q.stream(), *user_q.stream()]:
            if doc.id not in seen:
                seen.add(doc.id)
                merged.append(doc)
        return merged

    def fetch_tasks():
        tasks = db.collection("projects").document(project_id).collection("tasks").get()
        result = []
        for t in tasks:
            td = t.to_dict()
            td["id"] = t.id
            for k, v in td.items():
                if hasattr(v, "isoformat"):
                    td[k] = v.isoformat()
            result.append(td)
        return result

    def fetch_files():
        files = db.collection("projects").document(project_id).collection("files").get()
        return [
            {"id": f.id, "name": (fd := f.to_dict()).get("name", ""), "mimeType": fd.get("mimeType", "")}
            for f in files
            if uid not in (f.to_dict() or {}).get("usersBlocked", [])
            and user_role not in (f.to_dict() or {}).get("rolesBlocked", [])
        ]

    all_results = await asyncio.gather(
        *[asyncio.to_thread(run_kb_search, v) for v in query_vectors],
        asyncio.to_thread(fetch_tasks),
        asyncio.to_thread(fetch_files),
    )

    kb_by_category = all_results[: len(_DASHBOARD_QUERIES)]
    tasks_data = all_results[len(_DASHBOARD_QUERIES)]
    files_data = all_results[len(_DASHBOARD_QUERIES) + 1]

    seen_ids: set[str] = set()
    citations: list[dict] = []
    for i, (category, _) in enumerate(_DASHBOARD_QUERIES):
        for doc in kb_by_category[i]:
            if doc.id in seen_ids:
                continue
            seen_ids.add(doc.id)
            data = doc.to_dict()
            meta = data.get("metadata", {})
            citations.append({
                "doc_id": doc.id,
                "source": meta.get("source", meta.get("file_id", "Unknown")),
                "content": data.get("page_content", data.get("content", "")),
                "category": category,
                "metadata": meta,
            })

    return json.dumps({"results": citations, "tasks": tasks_data, "files": files_data})


@check_project_access(required_role="viewer")
async def gather_project_data(project_id: str, tool_context: ToolContext = None, _user_info: dict = None) -> str:
    """Alle verfügbaren Projektdaten für Dashboard/Statusbericht sammeln."""
    return await _gather_impl(project_id, _user_info["uid"], _user_info["role"])


# ---------------------------------------------------------------------------
# show_project_dashboard — gather + LLM extract + build payload, all in one tool
# ---------------------------------------------------------------------------

_extract_model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    max_output_tokens=8192,
    max_retries=3,
    vertexai=True,
    project=FIREBASE_PROJECT_ID,
    location=VERTEX_LOCATION,
    thinking_budget=0,
).with_structured_output(ProjectDashboardInput)

_EXTRACT_SYSTEM = """Du bist ein Experte für Projektcontrolling im Schweizer Bauwesen.
Du erhältst Rohdaten eines Bauprojekts (Wissensdatenbank-Ergebnisse, Aufgaben, Dateien).
Extrahiere daraus ein vollständiges Projekt-Dashboard.

Heute: {today}
Projekt-ID: {project_id}

Regeln:
- overall_status: "red" bei kritischen Problemen/Budgetüberschreitung, "yellow" bei Risiken, "green" sonst
- report_date: heutiges Datum im Format DD.MM.YYYY
- Budgets und Kosten in Tsd. CHF
- Meilenstein-Daten als TT.MM.JJJJ
- Verwende die tatsächlichen Daten aus den Rohdaten — erfinde nichts
- Wenn Daten fehlen, lasse die entsprechenden Listen leer
"""


@check_project_access(required_role="viewer")
async def show_project_dashboard(
    project_id: str = None, tool_context: ToolContext = None, _user_info: dict = None
) -> str:
    """Projekt-Dashboard anzeigen: Kosten, Termine, Qualität und Risiken auf einen Blick.

    Sammelt automatisch alle verfügbaren Projektdaten und erstellt das Dashboard.
    Kein vorheriger Datenabruf nötig.
    """
    uid = _user_info["uid"]
    user_role = _user_info["role"]

    try:
        raw_data = await _gather_impl(project_id, uid, user_role)
    except Exception:
        raw_data = json.dumps({"results": [], "tasks": [], "files": []})

    today_str = date.today().strftime("%d.%m.%Y")
    system_prompt = _EXTRACT_SYSTEM.format(today=today_str, project_id=project_id)
    try:
        dashboard_input: ProjectDashboardInput = await _extract_model.ainvoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": raw_data},
        ])
    except Exception:
        dashboard_input = ProjectDashboardInput(
            project_name=project_id,
            report_date=today_str,
            overall_status="yellow",
            overall_summary="Dashboard konnte nicht vollständig erstellt werden.",
        )

    return json.dumps(_build_dashboard_payload(dashboard_input))


# ---------------------------------------------------------------------------
# generate_project_dashboard — direct/manual variant, LLM supplies all fields itself
# ---------------------------------------------------------------------------

def generate_project_dashboard(
    project_name: str,
    report_date: str,
    overall_status: Literal["green", "yellow", "red"],
    overall_summary: str,
    project_id_label: str | None = None,
    budget_total: float | None = None,
    forecast_total: float | None = None,
    currency: str = "CHF",
    cost_items: list[CostLineItem] | None = None,
    nachtrag_items: list[CostLineItem] | None = None,
    milestones: list[MilestoneItem] | None = None,
    schedule_summary: str | None = None,
    quality_items: list[QualityItem] | None = None,
    quality_summary: str | None = None,
    risk_items: list[RiskItem] | None = None,
) -> str:
    """Projekt-Dashboard / Kommandocenter rendern mit Kosten, Zeitplan, Qualität und Risiken."""
    inp = ProjectDashboardInput(
        project_name=project_name,
        project_id_label=project_id_label,
        report_date=report_date,
        overall_status=overall_status,
        overall_summary=overall_summary,
        budget_total=budget_total,
        forecast_total=forecast_total,
        currency=currency,
        cost_items=cost_items or [],
        nachtrag_items=nachtrag_items or [],
        milestones=milestones or [],
        schedule_summary=schedule_summary,
        quality_items=quality_items or [],
        quality_summary=quality_summary,
        risk_items=risk_items or [],
    )
    return json.dumps(_build_dashboard_payload(inp))
