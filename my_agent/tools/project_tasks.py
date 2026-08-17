import asyncio
import json
from typing import Literal

from firebase_admin import firestore
from google.adk.tools.tool_context import ToolContext

from common.access import _fetch_user_projects, _firestore_serializer, check_project_access
from common.approval import require_confirmation


async def list_tasks_across_projects(tool_context: ToolContext) -> str:
    """Alle Aufgaben/Mängel über alle Projekte des Nutzers hinweg abrufen.

    Nutze dies für projektübergreifende Übersichten, z.B. "Was sind meine offenen Aufgaben?"
    oder "Zeig mir alle Aufgaben in allen meinen Projekten".
    Jede Aufgabe enthält project_id und project_name für die Zuordnung.
    """
    uid = tool_context.user_id
    if not uid:
        return json.dumps({"error": "Not authenticated"})

    projects = await _fetch_user_projects(uid)
    db = firestore.client()

    async def fetch_tasks_for_project(project: dict) -> list[dict]:
        project_id = project["id"]
        project_name = project.get("name", project_id)

        def _load():
            tasks = db.collection("projects").document(project_id).collection("tasks").get()
            result = []
            for task in tasks:
                task_data = task.to_dict()
                task_data["id"] = task.id
                task_data["project_id"] = project_id
                task_data["project_name"] = project_name
                for key, value in task_data.items():
                    if hasattr(value, "isoformat"):
                        task_data[key] = value.isoformat()
                result.append(task_data)
            return result

        return await asyncio.to_thread(_load)

    all_tasks = await asyncio.gather(*[fetch_tasks_for_project(p) for p in projects])
    flat = [task for project_tasks in all_tasks for task in project_tasks]
    return json.dumps(flat, default=_firestore_serializer)


async def list_my_projects(tool_context: ToolContext) -> str:
    """Übersicht aller Projekte des Nutzers abrufen.

    Nutze dies für Projektübersichten und um project_ids für andere Tools zu ermitteln.
    Auch als Vergleichsquelle bei Conversion-Bewertungen (historische Projekte finden).
    """
    uid = tool_context.user_id
    if not uid:
        return json.dumps({"error": "Not authenticated"})
    projects = await _fetch_user_projects(uid)
    return json.dumps(projects, default=_firestore_serializer)


@check_project_access(required_role="viewer")
async def list_tasks(project_id: str, tool_context: ToolContext = None, _user_info: dict = None) -> str:
    """Alle Aufgaben/Mängel eines Projekts auflisten.

    Nutze dies um Details, Status und potenzielle Probleme in einem Projekt zu finden.
    MUSS vor update_task_progress aufgerufen werden, wenn die task_id unbekannt ist.
    Zeige dem Nutzer die Aufgaben nach NAMEN (nicht nach ID).
    """
    db = firestore.client()
    tasks = db.collection("projects").document(project_id).collection("tasks").get()
    result = []
    for task in tasks:
        task_data = task.to_dict()
        task_data["id"] = task.id
        for key, value in task_data.items():
            if hasattr(value, "isoformat"):
                task_data[key] = value.isoformat()
        result.append(task_data)
    return json.dumps(result)


@require_confirmation(lambda project_id, task_id, progress="0", **_: f"Fortschritt von Aufgabe {task_id} auf {progress}% setzen?")
@check_project_access(required_role="editor")
def update_task_progress(
    project_id: str,
    task_id: str,
    progress: Literal["0", "50", "100"] = "0",
    tool_context: ToolContext = None,
    _user_info: dict = None,
) -> str:
    """Fortschritt/Status einer Aufgabe setzen.

    Status-Mapping (leite den Wert selbst ab, frage NIEMALS den Nutzer nach 0/50/100):
    - "nicht begonnen" / "offen" → progress "0"
    - "in Bearbeitung" → progress "50"
    - "abgeschlossen" / "fertig" → progress "100"

    Workflow:
    - Einzelne Aufgabe: Falls task_id unbekannt, ZUERST list_tasks aufrufen, passende
      Aufgabe per NAME finden, dann update_task_progress(project_id, task_id, progress).
    - "Alle Aufgaben": list_tasks aufrufen, dann für JEDE task_id einzeln
      update_task_progress aufrufen (mehrere Aufrufe nacheinander).
    - Keine spezifische Aufgabe genannt: list_tasks aufrufen, Liste zeigen, nach dem
      NAMEN der Aufgabe fragen (nicht nach der ID).
    - Aufgabe aus dem bisherigen Gesprächsverlauf bekannt: SOFORT aufrufen ohne Rückfrage.
    """
    db = firestore.client()
    (
        db.collection("projects")
        .document(project_id)
        .collection("tasks")
        .document(task_id)
        .update({"progress": int(progress)})
    )
    return task_id


@require_confirmation(lambda project_id, task_id, **_: f"Aufgabe {task_id} wirklich löschen?")
@check_project_access(required_role="editor")
def delete_task(project_id: str, task_id: str, tool_context: ToolContext = None, _user_info: dict = None) -> str:
    """Eine Aufgabe aus einem Projekt löschen."""
    db = firestore.client()
    (
        db.collection("projects")
        .document(project_id)
        .collection("tasks")
        .document(task_id)
        .delete()
    )
    return task_id
