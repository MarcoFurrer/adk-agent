import json

from google.adk.tools.tool_context import ToolContext


def get_project_context(tool_context: ToolContext) -> str:
    """Aktuellen Projektkontext abrufen.

    Gibt die aktuelle project_id zurück (null wenn kein Projekt aktiv ist).
    Nutze dies bevor du projekt-spezifische Tools aufrufst, um die project_id zu ermitteln.
    """
    project_id = (tool_context.state or {}).get("project_id") or None
    return json.dumps({"project_id": project_id})
