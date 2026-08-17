"""
image_generation.py — General-purpose AI image generation tool.

Supports two modes:
  - Text-to-image: generate from a prompt alone.
  - Image-to-image: use the most recent image in the chat as a base, then apply the prompt.

Uses gemini-2.5-flash-image (IMAGE modality via google-genai SDK). Returns the result as
structured tool output — the frontend renders it as an image card keyed off this tool's name
(replacing the old push_ui_message("generated_image", ...) call).

Note: the original LangGraph version also auto-saved Concrete-AI edits as a sibling file next
to the source, using parentId/sourceFileId metadata smuggled into the chat message's media
block. ADK's Content/Part model has no equivalent free-form metadata field, so that auto-save
now takes those as explicit optional tool args instead of reading them from attachment metadata
— wire that up from the frontend attachment flow when it's built.
"""

import asyncio
import base64
import os
import urllib.request
from io import BytesIO
from typing import Optional

from google import genai
from google.genai import types as genai_types
from google.adk.tools.tool_context import ToolContext
from PIL import Image

from .files import save_edited_image_result
from common.env import FIREBASE_PROJECT_ID, VERTEX_LOCATION
from common.history import latest_user_media

GROK_MODEL = "grok-imagine-image-quality"


def _compress(img_bytes: bytes, max_px: int = 1024, quality: int = 85) -> tuple[bytes, str]:
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    img.thumbnail((max_px, max_px), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), "image/jpeg"


def _image_data_uri(image_bytes: bytes, mime_type: str) -> str:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def _call_grok_image_edit_sync(image_bytes: bytes, mime_type: str, prompt: str) -> tuple[bytes | None, str | None]:
    """Synchronous wrapper to call Grok Imagine for image-to-image edits."""
    try:
        api_key = os.getenv("XAI_API_KEY")
        if not api_key:
            return None, "XAI_API_KEY ist nicht gesetzt."

        import xai_sdk

        async def _do_call():
            client = xai_sdk.AsyncClient(api_key=api_key)
            response = await client.image.sample(
                prompt=prompt,
                model=GROK_MODEL,
                image_url=_image_data_uri(image_bytes, mime_type),
                image_format="base64",
            )
            image_data = await response.image
            if isinstance(image_data, str):
                image_data = base64.b64decode(image_data)
            return image_data, None

        return asyncio.run(_do_call())
    except Exception as exc:
        print(f"[image_generation] Grok edit failed: {exc}")
        return None, str(exc)


def _call_gemini(
    prompt: str,
    input_image: Optional[tuple[bytes, str]] = None,
) -> tuple[Optional[tuple[bytes, str]], Optional[str]]:
    """Call gemini-2.5-flash-image with IMAGE output modality.

    input_image — if provided, sent as the first part (image-to-image).
    Returns ((image_bytes, mime_type), None) on success, or (None, error_str) on failure.
    """
    try:
        client = genai.Client(vertexai=True, project=FIREBASE_PROJECT_ID, location=VERTEX_LOCATION)

        parts: list = []
        if input_image:
            img_bytes, img_mime = input_image
            parts.append(genai_types.Part.from_bytes(data=img_bytes, mime_type=img_mime))
        parts.append(genai_types.Part.from_text(text=prompt))

        response = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=parts,
            config=genai_types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )

        if not response.candidates or not response.candidates[0].content.parts:
            return None, "Gemini returned no candidates or parts (possibly blocked by safety filters)"

        for part in response.candidates[0].content.parts:
            if part.inline_data and part.inline_data.mime_type.startswith("image/"):
                raw = part.inline_data.data
                if isinstance(raw, str):
                    raw = base64.b64decode(raw)
                return (raw, part.inline_data.mime_type), None

        return None, "Gemini returned no image part in the response (text only or safety block)"
    except Exception as exc:
        print(f"[image_generation] Gemini call failed: {exc}")
        return None, str(exc)


def generate_image(
    prompt: str,
    use_chat_image: bool = False,
    project_id: str | None = None,
    parent_id: str | None = None,
    source_project_file_id: str | None = None,
    source_file_name: str | None = None,
    tool_context: ToolContext = None,
) -> str:
    """Generates or edits an image using AI.

    CRITICAL FOR REDO / EDIT via Concrete AI:
    - When the user attaches an image with "Concrete AI" and says "Redo this image again" + specific request
      (e.g. "remove the books", "entferne die Gläser", "take the clutter off the table")
      → call with use_chat_image=True.

    The tool now:
    - Uses Grok Imagine for edits (same high-quality model as immo ausgeräumt/bearbeitet).
    - Prioritizes the user's exact request: "ONLY perform the requested change".
    - Shows the result in chat.

    Pass the user's request as the prompt. Explicit removals/changes will now be applied.
    If the frontend attached the source file's project/folder context (parent_id,
    source_project_file_id, source_file_name), pass those through to auto-save the edit
    as a sibling of the original.
    """
    input_image: Optional[tuple[bytes, str]] = None
    effective_prompt = prompt
    use_grok = False

    is_concrete_ai_edit = use_chat_image or (prompt or "").startswith("Redo this image again") or (prompt or "").lower().startswith("ändere folgendes bild")
    if is_concrete_ai_edit:
        media = latest_user_media(tool_context, mime_prefix="image/") if tool_context else None
        if media:
            input_image = _compress(media.data, max_px=1536, quality=88)

            user_request = prompt.strip()
            effective_prompt = (
                f"Professional real estate photography edit. "
                f"Apply ONLY the following user request and nothing else: {user_request} "
                f"Keep exact camera angle, room geometry, lighting style, and all elements that the user did not explicitly ask to change. "
                f"If the user asked to remove something, remove it cleanly."
            )
            use_grok = True
        else:
            return (
                "use_chat_image war True, aber es wurde kein Bild im Chat gefunden. "
                "Bitte lade zuerst ein Bild hoch oder versuche es erneut."
            )

    if use_grok and input_image:
        result_bytes, gen_error = _call_grok_image_edit_sync(input_image[0], input_image[1], effective_prompt)
        result = (result_bytes, input_image[1]) if result_bytes else None
        gen_error = None if result_bytes else gen_error
    else:
        result, gen_error = _call_gemini(effective_prompt, input_image=input_image)

    img_bytes = None
    img_mime = None
    if result:
        img_bytes, img_mime = _compress(result[0], max_px=1536, quality=88)
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")
        data_uri = f"data:{img_mime};base64,{img_b64}"
        status = "generated"
    else:
        print(f"[image_generation] generation failed: {gen_error}")
        data_uri = None
        status = "failed"

    input_data_uri: Optional[str] = None
    if input_image:
        b64 = base64.b64encode(input_image[0]).decode("utf-8")
        input_data_uri = f"data:{input_image[1]};base64,{b64}"

    payload = {
        "prompt": prompt,
        "generated_image": data_uri,
        "input_image": input_data_uri,
        "status": status,
        "mode": "image_to_image" if use_chat_image else "text_to_image",
    }

    if is_concrete_ai_edit and status == "generated" and img_bytes:
        uid = tool_context.user_id if tool_context else None
        proj = project_id or ((tool_context.state or {}).get("project_id") if tool_context else None)
        saved = save_edited_image_result(
            proj, parent_id, source_project_file_id, source_file_name, img_bytes, img_mime, uid
        )
        if saved:
            payload["saved"] = saved

    if status == "generated":
        mode_label = "Bild-zu-Bild-Transformation" if use_chat_image else "Text-zu-Bild-Generierung"
        payload["message"] = (
            f"Die {mode_label} war erfolgreich. Das Bild wurde im Chat angezeigt. "
            f"Beschreibe dem Nutzer kurz, was generiert wurde."
        )
    else:
        payload["message"] = (
            f"Die Bildgenerierung ist fehlgeschlagen. Technischer Fehler: {gen_error}. "
            f"Teile dem Nutzer diesen Fehler mit."
        )

    import json
    return json.dumps(payload)
