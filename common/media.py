"""Multimodal preprocessing — ADK before_model_callback port of file_utils.py.

Gemini natively handles images and PDFs but:
  - Rejects DOCX MIME types (400 INVALID_ARGUMENT) — extract to text instead.
  - Can't reliably fetch arbitrary HTTPS file URIs — inline as bytes instead.

Same two fixes as the original, just operating on `google.genai.types.Content`/`Part`
(LlmRequest.contents) instead of LangChain message content blocks.
"""

import io
import urllib.request

from docx import Document
from google.genai import types

DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def extract_docx_text(raw: bytes) -> str:
    doc = Document(io.BytesIO(raw))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip():
                paragraphs.append(row_text)
    return "\n".join(paragraphs)


def _localize_remote_part(part: types.Part) -> types.Part:
    uri = part.file_data.file_uri
    mime = part.file_data.mime_type or "application/octet-stream"
    try:
        with urllib.request.urlopen(uri, timeout=30) as resp:
            raw = resp.read()
    except Exception as exc:
        print(f"[media] Failed to fetch {uri}: {exc}")
        return types.Part.from_text(text=f"[File could not be loaded: {uri}]")

    if mime == DOCX_MIME_TYPE:
        return types.Part.from_text(text=f"[Document]\n\n{extract_docx_text(raw)}")
    return types.Part.from_bytes(data=raw, mime_type=mime)


async def preprocess_attachments(callback_context, llm_request) -> None:
    """before_model_callback: rewrite unsupported/remote media parts in llm_request.contents."""
    for content in llm_request.contents or []:
        if not content.parts:
            continue
        new_parts = []
        for part in content.parts:
            if part.inline_data and part.inline_data.mime_type == DOCX_MIME_TYPE:
                text = extract_docx_text(part.inline_data.data)
                filename = part.inline_data.display_name or "document.docx"
                new_parts.append(types.Part.from_text(text=f"[Document: {filename}]\n\n{text}"))
            elif part.file_data and part.file_data.file_uri and part.file_data.file_uri.startswith(("http://", "https://")):
                new_parts.append(_localize_remote_part(part))
            else:
                new_parts.append(part)
        content.parts = new_parts
    return None
