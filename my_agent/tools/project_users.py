import asyncio
import json

from firebase_admin import firestore
from google.adk.tools.tool_context import ToolContext

from common.access import _firestore_serializer, check_project_access


async def fetch_project_members(project_id: str) -> list[dict]:
    """Fetch active members of a project with their profile info.

    Queries projects/{project_id}/users (active only), then enriches each
    entry with name, surname, and trade from users/{uid}.
    Returns a list of dicts: [{uid, name, trade, role, email}].
    Exported so agentweather nodes can call it directly without going through auth.
    """
    db = firestore.client()

    def _load():
        user_docs = db.collection("projects").document(project_id).collection("users").get()
        members = []
        for doc in user_docs:
            data = doc.to_dict() or {}
            if data.get("status") not in ("active", None):
                continue
            uid = doc.id
            if "@" in uid:
                continue

            profile = {}
            try:
                profile = (db.collection("users").document(uid).get().to_dict()) or {}
            except Exception:
                pass

            name_parts = [profile.get("name", ""), profile.get("surname", "")]
            full_name = " ".join(p for p in name_parts if p).strip()

            members.append({
                "uid": uid,
                "name": full_name or data.get("email", uid),
                "email": profile.get("email") or data.get("email", ""),
                "role": data.get("role", "viewer"),
                "trade": profile.get("trade") or profile.get("companyName") or "",
            })
        return members

    return await asyncio.to_thread(_load)


@check_project_access(required_role="viewer")
async def list_project_users(project_id: str, tool_context: ToolContext = None, _user_info: dict = None) -> str:
    """Liste alle aktiven Mitglieder eines Projekts mit Name, Rolle und Gewerk auf.

    Nutze dies bevor du Aufgaben erstellst, um passende Personen nach Gewerk
    (Maler, Dachdecker, Polier, …) zuzuweisen.
    Gibt zurück: [{uid, name, email, role, trade}]
    """
    members = await fetch_project_members(project_id)
    return json.dumps(members, default=_firestore_serializer)
