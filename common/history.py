"""Chat-history/attachment helpers.

LangGraph kept the whole conversation in graph state (``state["messages"]``), so
tools walked it directly to find previously uploaded PDFs/images. ADK keeps
conversation history on the session instead (``tool_context.session.events``) —
these helpers are the direct replacement for the half-dozen near-duplicate
``_all_pdfs`` / `_collect_chat_pdfs`` / ``_extract_latest_image`` helpers that were
scattered across the original tool modules.
"""

import urllib.request
from dataclasses import dataclass

from google.adk.tools.tool_context import ToolContext


@dataclass
class MediaPart:
    filename: str
    mime_type: str
    data: bytes


def iter_user_media_parts(tool_context: ToolContext, mime_prefix: str | None = None):
    """Yield attachments from user turns, most recent first.

    Inline (base64) parts are returned directly. ``file_data`` parts (remote URIs)
    are fetched eagerly so callers always get raw bytes, same as the old
    ``async_localize_remote_media`` step.
    """
    events = list(tool_context.session.events or [])
    for event in reversed(events):
        if event.author != "user" or not event.content or not event.content.parts:
            continue
        for part in event.content.parts:
            if part.inline_data and part.inline_data.data:
                mime = part.inline_data.mime_type or "application/octet-stream"
                if mime_prefix and not mime.startswith(mime_prefix):
                    continue
                yield MediaPart(
                    filename=part.inline_data.display_name or "file",
                    mime_type=mime,
                    data=part.inline_data.data,
                )
            elif part.file_data and part.file_data.file_uri:
                uri = part.file_data.file_uri
                mime = part.file_data.mime_type or "application/octet-stream"
                if mime_prefix and not mime.startswith(mime_prefix):
                    continue
                if not uri.startswith(("http://", "https://")):
                    continue
                try:
                    with urllib.request.urlopen(uri, timeout=30) as resp:
                        raw = resp.read()
                except Exception:
                    continue
                yield MediaPart(
                    filename=part.file_data.display_name or "file",
                    mime_type=mime,
                    data=raw,
                )


def latest_user_media(tool_context: ToolContext, mime_prefix: str | None = None) -> MediaPart | None:
    for part in iter_user_media_parts(tool_context, mime_prefix=mime_prefix):
        return part
    return None


def all_user_media(tool_context: ToolContext, mime_prefix: str | None = None) -> list[MediaPart]:
    return list(iter_user_media_parts(tool_context, mime_prefix=mime_prefix))


def latest_user_media_refs(tool_context: ToolContext) -> list[dict[str, str]]:
    """Name -> storage reference (URI) for attachments in the most recent user turn,
    without downloading bytes. Used by tools that just need to link an attachment
    (e.g. propose_tasks' `attachedFiles`), not read its content.
    """
    events = list(tool_context.session.events or [])
    for event in reversed(events):
        if event.author != "user" or not event.content or not event.content.parts:
            continue
        refs = [
            {"name": part.file_data.display_name, "file_ref": part.file_data.file_uri}
            for part in event.content.parts
            if part.file_data and part.file_data.file_uri and part.file_data.display_name
        ]
        if refs:
            return refs
    return []
