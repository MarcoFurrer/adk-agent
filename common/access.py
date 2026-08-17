"""Auth-context conventions shared by every agent.

ADK sessions carry two identity-bearing fields set by the (future) proxy in front of
the agent at session-creation time — see the plan's auth caveat:

  - ``session.user_id``     — the verified Firebase uid (native ADK field).
  - ``session.state``       — arbitrary metadata: ``project_id``, ``stripeId``,
                               ``lernmedien``, ``corpusName``, etc.

Tools read both via ``tool_context.user_id`` / ``tool_context.state`` instead of
LangGraph's ``config["configurable"]["langgraph_auth_user"]``.
"""

import asyncio
import inspect
import json
from datetime import datetime
from functools import wraps
from typing import Literal

from firebase_admin import firestore
from google import genai
from google.genai.types import EmbedContentConfig
from google.adk.tools.tool_context import ToolContext

from . import firebase as _firebase  # noqa: F401  (side effect: initializes firebase_admin)
from .env import FIREBASE_PROJECT_ID


def get_current_datetime() -> str:
    """Aktuelles Datum und Uhrzeit abrufen.

    MUSS aufgerufen werden bevor Aufgaben erstellt werden, damit das korrekte Jahr
    und Datum verwendet wird. Niemals ein Datum aus dem Gedächtnis annehmen.
    """
    now = datetime.now()
    return json.dumps({
        "datetime": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "year": now.year,
        "weekday": now.strftime("%A"),
    })


def _resolve_canonical_project_id(tool_context: ToolContext, kwargs: dict) -> str | None:
    """Prefer session metadata, then the LLM-supplied tool arg."""
    pid = (tool_context.state or {}).get("project_id")
    if pid is not None and str(pid).strip():
        return str(pid).strip()

    lp = kwargs.get("project_id")
    if lp is not None and str(lp).strip():
        return str(lp).strip()

    return None


def check_project_access(
    required_role: Literal["viewer", "editor", "admin"] = "viewer",
):
    """Decorator: verify user role before executing a tool.

    Resolves ``project_id`` (session state, then the LLM's tool arg), looks up the
    caller's role for that project in Firestore, and injects ``_user_info`` into
    the wrapped function's kwargs if it accepts that parameter.
    """
    role_hierarchy = {"viewer": 0, "editor": 1, "admin": 2}

    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            tool_context: ToolContext | None = kwargs.get("tool_context")
            if tool_context is None:
                return json.dumps({"error": "Access denied. Missing project_id or session."})

            canonical = _resolve_canonical_project_id(tool_context, kwargs)
            if not canonical:
                return json.dumps({"error": "Access denied. Missing project_id or config."})
            kwargs["project_id"] = canonical
            project_id = canonical

            uid = tool_context.user_id
            if uid:
                def check_access():
                    db = firestore.client()
                    doc = (
                        db.collection("users")
                        .document(uid)
                        .collection("projects")
                        .document(project_id)
                        .get()
                    )
                    if not doc.exists:
                        return None, "Access denied. User is not a member of this project."
                    user_role = doc.to_dict().get("role", "viewer")
                    if role_hierarchy.get(user_role, 0) < role_hierarchy.get(required_role, 0):
                        return None, f"Access denied. {required_role.capitalize()} role required."
                    return {"uid": uid, "role": user_role}, None

                user_info, error = await asyncio.to_thread(check_access)
                if error:
                    return json.dumps({"error": error})

                sig = inspect.signature(func)
                if "_user_info" in sig.parameters:
                    kwargs["_user_info"] = user_info

            if inspect.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return await asyncio.to_thread(func, *args, **kwargs)

        # ADK builds the LLM-facing function schema straight from this signature,
        # excluding only the (type- or name-detected) tool_context param — unlike
        # LangChain's @tool it has no notion of "private" args. Strip _user_info
        # (injected by this decorator, never LLM-supplied) so it doesn't leak in.
        original_sig = inspect.signature(func)
        wrapper.__signature__ = original_sig.replace(
            parameters=[p for name, p in original_sig.parameters.items() if not name.startswith("_")]
        )
        return wrapper

    return decorator


def _firestore_serializer(obj):
    return obj.isoformat() if hasattr(obj, "isoformat") else str(obj)


async def _fetch_user_projects(uid: str) -> list[dict]:
    """Return all projects a user is a member of, enriched with full project details."""
    def _load():
        db = firestore.client()
        membership_docs = list(
            db.collection("users").document(uid).collection("projects").stream()
        )
        results = []
        for m in membership_docs:
            m_dict = m.to_dict()
            entry = {**m_dict, "id": m.id}
            pdoc = db.collection("projects").document(m.id).get()
            if pdoc.exists:
                entry.update(pdoc.to_dict() or {})
            results.append(entry)
        return results

    return await asyncio.to_thread(_load)


async def _embed_query(query: str) -> list[float]:
    """Embed a query string using gemini-embedding-001 via europe-west4 (1024d)."""
    client = genai.Client(
        vertexai=True,
        project=FIREBASE_PROJECT_ID,
        location="europe-west4",
    )
    response = await asyncio.to_thread(
        client.models.embed_content,
        model="gemini-embedding-001",
        contents=query,
        config=EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=1024),
    )
    return response.embeddings[0].values
