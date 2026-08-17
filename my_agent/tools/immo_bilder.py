"""Immo-Bilder: Wohnungsfotos aus dem Projekt-Dateibaum via Grok Imagine aufbereiten."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple
from io import BytesIO

from firebase_admin import firestore, storage
from PIL import Image, ImageOps
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from google.adk.tools.tool_context import ToolContext
from pydantic import BaseModel, Field

from .eisenlisten import (
    _blob_download_url,
    _default_acl,
    _update_blob_and_doc,
)
from common.access import _firestore_serializer, check_project_access
from common.env import FIREBASE_PROJECT_ID, VERTEX_LOCATION
from .files import _is_allowed_media_url

LEGACY_OUTPUT_FOLDER_NAME = "Bearbeitet"
EDITED_NAME_SUFFIX = " - bearbeitet"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".gif")
GROK_MODEL = "grok-imagine-image-quality"
IMMO_GROK_MAX_CONCURRENT = max(1, int(os.getenv("IMMO_GROK_MAX_CONCURRENT", "3")))
IMMO_GROK_RETRY_ATTEMPTS = max(1, int(os.getenv("IMMO_GROK_RETRY_ATTEMPTS", "4")))
IMMO_GROK_RETRY_BASE_DELAY = max(0.5, float(os.getenv("IMMO_GROK_RETRY_BASE_DELAY", "2.0")))
IMMO_OUTLET_PRECOUNT = os.getenv("IMMO_OUTLET_PRECOUNT", "1").lower() in ("1", "true", "yes")
IMMO_OUTLET_VALIDATION = os.getenv("IMMO_OUTLET_VALIDATION", "1").lower() in ("1", "true", "yes")
IMMO_OUTLET_VALIDATION_RETRIES = max(0, int(os.getenv("IMMO_OUTLET_VALIDATION_RETRIES", "1")))
_GCP_PROJECT = FIREBASE_PROJECT_ID
_VERTEX_LOCATION = VERTEX_LOCATION

_IMMO_BATHROOM_FIXTURES_RULES = (
    "BATHROOM FIXTURES — fixed installed items, NEVER remove or hide in any mode: "
    "CHROME TOOTHBRUSH GLASS HOLDERS (Chrom Zahnglas-Halter, Zahngläser) mounted above or beside the washbasin — "
    "including chrome recessed wall cups directly above the sink — "
    "always keep every holder and glass exactly as in the input; only tidy around them, never remove, hide or relocate. "
    "CHROME TOWEL RODS AND RAILS (Chrom Handtuchstangen, Handtuchmetallstangen) — "
    "always keep every visible rod, rail, ring or bar exactly as in the input, even if partially hidden behind a towel or mirror. "
    "TOWEL-ON-ROD INFERENCE — IF a towel, washcloth or fabric hangs in the bathroom (especially near sink, shower or wall) "
    "AND no metal rod/rail is clearly visible: "
    "THEN infer a fixed chrome towel rod exists behind, under or beside the towel; "
    "KEEP the towel exactly as shown — do NOT remove it; preserve the implied fixed installation. "
    "IF a towel is hung on a clearly visible rod: leave towel and rod exactly as in the input. "
    "IF uncertain whether a towel is on a fixed rail or is loose clutter: keep the towel exactly as in the input. "
    "SOAP DISPENSERS, FAUCETS/TAPS/MIXERS, SOAP DISHES/BOWLS — always keep every one; only tidy around them, never remove or hide. "
    "TOILET SIPHON AND ECCENTRIC ROD (WC Siphon, Exzenterstange) — NEVER remove; always keep exactly as in the input. "
    "These bathroom fixtures are NEVER loose clutter — never treat them as removable in tidy or emptied modes. "
)

_IMMO_STECKDOSEN_RULES = (
    "***ABSOLUTE HIGHEST PRIORITY — STECKDOSEN (VIOLATION = COMPLETE FAILURE)*** "
    "Under NO circumstances may you invent, add, suggest or hallucinate new electrical outlets, "
    "light switches, socket covers, wall plates or switches. "
    "This is the most common error and makes the image unusable for the customer. "
    "Every wall area that becomes visible after removing furniture or clutter must remain 100% identical "
    "to the surrounding wall — same color, same texture, no new objects, no shadows, no hints, no logical outlets. "
    "Only outlets clearly visible in the input image may be copied 1:1 (position, size, count, Swiss Type J). "
    "Output outlet count must be less than or equal to input count. More = serious error. "
    "Forbidden: outlets on newly cleared walls, behind former furniture, in corners, on smooth bare surfaces. "
    "Empty wall = sacred ground. Do not touch it. "
)

_IMMO_FINAL_COMPLIANCE_CHECK = (
    "FINAL COMPLIANCE CHECK before output: count all outlets. "
    "Did any appear that were not exactly present in the input? "
    "Are empty walls still empty? If not, correct immediately before delivering the image. "
)

_IMMO_STECKDOSEN_BOOKEND = (
    "RULE #0 — STECKDOSEN: Do not add or remove any electrical outlet. "
    "Outlet count in output must be less than or equal to input. "
    "Bare wall or backsplash where input had no outlet must stay bare. "
)

_IMMO_FORBIDDEN = (
    "FORBIDDEN: NEVER add, invent, generate or hallucinate anything not in the input: "
    "no new furniture, fixtures, plants, accessories, decoration, windows, radiators, shelves, pipes, or structural elements. "
    "NEVER remove, replace, rearrange, repaint, retexture or hide fixed installations: "
    "walls, partitions, tiled bathroom walls, doors, windows, floor patterns, built-in kitchen elements "
    "(cabinets, worktops, backsplashes, appliances), all furniture, coat stands, wall pictures, large plants, carpets. "
    "NEVER invent windows on solid walls. "
    "NEVER remove shower curtains, bath curtains or any curtain (Vorhang); never substitute with glass doors. "
    "NEVER change materials, colors, textures or surface finishes. "
    "NEVER make furniture disappear or empty shelves or cabinets completely. "
)

_IMMO_PRESERVE_STANDARD = (
    "PRESERVE — keep pixel-identical to the input (position, count, shape, materials): "
    + _IMMO_BATHROOM_FIXTURES_RULES
    + "All furniture and fixed elements: sofas, armchairs, beds, benches, stools, ottomans, dressers, shelves, cabinets, "
    "chairs, tables, coat stands, carpets, large decoration, large plants, pictures on walls. "
    "Room geometry, perspective, camera angle, walls, doors, windows, floor and floor patterns (same layout and direction). "
    "Dark or large furniture in foreground and background must stay. "
    "Curtains: same position, color, folds, and state. "
    "KITCHEN — not a staging or completion job: every fixed cabinet, worktop, backsplash, and built-in appliance unchanged. "
    "MATERIALS AND SURFACES — 100% identical: countertop materials, cabinet fronts, backsplash, tiles, wood, stone, laminate, paint, textures. "
)

_IMMO_TASK_STANDARD = (
    "TASK — professional real estate exposé photo; photorealistic and natural, still lived-in (not an empty showroom). "
    "You may change ONLY: (1) lighting/exposure/white balance and (2) removal of the loose items listed below. "
    "Do not redesign, renovate, complete, or finish the room — especially not kitchens. "
    "LIGHTING: brighten slightly, gently lift dark corners, even natural light, neutral white balance, natural lively colors; "
    "keep original atmosphere; no fake HDR, no overexposure, no artificial look. "
    "Remove ONLY these loose objects: "
    "loose papers, mail, magazines, cables, trash, bags, shoes on the floor, clothing, laundry baskets, toys, "
    "loose cosmetics and bottles, cups, dishes in the sink, loose utensils on countertops (not fixed cabinetry), "
    "excess small items on overcrowded shelves (reduce clutter but never empty shelves), small clutter on surfaces and windowsills. "
    "Light tidying only: straighten beds and pillows; close only ajar cupboard doors (never open closed doors); "
    "clear coat hooks except a few jackets discreetly. "
    "Keep exact room geometry, perspective and camera angle. "
    "Output = input with loose clutter removed and lighting adjusted only. "
)

IMMO_STAGING_PROMPT = (
    "Professional real estate photography for a sales exposé — photorealistic and natural, "
    "not artificial or like an empty showroom. "
    + _IMMO_STECKDOSEN_RULES
    + _IMMO_FORBIDDEN
    + _IMMO_PRESERVE_STANDARD
    + _IMMO_TASK_STANDARD
    + _IMMO_FINAL_COMPLIANCE_CHECK
    + _IMMO_STECKDOSEN_BOOKEND
    + "No structural changes, no watermarks."
)

IMMO_STAGING_MODE_STANDARD = "standard"
IMMO_STAGING_MODE_AUSGERAEUMT = "ausgeraeumt"
EDITED_NAME_SUFFIX_AUSGERAEUMT = " - ausgeräumt"

IMMO_STAGING_PROMPT_AUSGERAEUMT = (
    "Professional real estate photography for a sales exposé — photorealistic and natural. "
    + _IMMO_STECKDOSEN_RULES
    + "Lighting and camera settings like a professional real estate photographer: "
    "brighten the room overall a bit, brighten up dark spots and dark corners strongly, create beautiful even bright lighting like a brand new apartment, gently lift shadows, neutralize/adjust white balance for clean natural colors; no fake HDR, no overexposure, no artificial look. "
    "The room must appear COMPLETELY EMPTIED of loose personal items and clutter only — like before move-in but with all fixed built-in elements and installed fixtures still present and unchanged. "
    "This is NOT a full gut renovation or redesign. Use the input image as the exact structural reference. The fixed architecture, built-in furniture, vanities, counters, sanitary installations, handrails, railings, balustrades, floors, floor patterns and all fixed elements must stay exactly as in the input photo. Never remove or alter any handrail or railing. Never change or close any doors — leave every door exactly as it appears (open or closed). Never change the floor pattern, tile layout, wood plank direction or any floor surface details. "
    "**STRICT RULES — VIOLATIONS ARE NOT ALLOWED:** "
    "1. ONLY remove loose, movable, non-attached objects (clutter, personal belongings, stand-alone furniture, loose bottles, loose decoration). "
    + _IMMO_BATHROOM_FIXTURES_RULES
    + "2. NEVER remove, alter, move or hide ANY fixed elements. This includes: handrails, railings, balustrades, wooden stair railings and all fixed installations — they are 100% untouchable and must remain pixel-identical to the input. "
    "3. NEVER remove, alter, empty out or hide any fixed built-in elements: sinks, washbasins, vanity units, countertops, base cabinets, drawers, cupboard units, wall cabinets or any attached bathroom furniture. These must remain fully visible with their original structure and shape. "
    "4. NEVER change, open or close any doors. Leave every single door exactly as it appears in the input image (same position, same open/closed state). "
    "5. NEVER paint over, whiten or remove reflections from mirrors. Keep all mirrors fully reflective and exactly as they appear in the input, with the same reflections visible. "
    "6. NEVER ADD, INVENT, GENERATE OR HALLUCINATE any new objects that are not visible in the input image. This is strictly forbidden. No new radiators, no new heating elements, no new pipes, no new shelves, no new fixtures, no new furniture, no new anything. "
    "7. All radiators and heating elements visible in the input MUST stay 100% exactly as they are. Do not remove existing ones and do not add any new ones anywhere in the image. "
    "8. EMPTY SHELVES AND SURFACES RULE: Any shelf, built-in shelving unit, countertop or horizontal surface that is empty (or nearly empty) in the input image must remain completely empty. Do not add books, boxes, storage items, decoration or any objects whatsoever. If it is empty, keep it empty. If it has things, only remove loose items — do not rearrange or add. Empty shelves must stay visibly empty. "
    "9. ALL STORAGE DOORS (cupboards, cabinets, vanities): In the emptied version these must be fully closed. Never show open doors or interiors of storage units. "
    "10. NEVER change the floor pattern, floor material appearance, tile arrangement, wood plank direction, parquet, carpet pattern or any floor surface details. The floor must remain 100% pixel-identical to the input image — same layout, same direction, same tiles or planks. Do not alter, rotate, replace or redraw the floor. "
    "11. NEVER remove, open, shorten, or alter any walls, wall partitions, or tiled bathroom walls. All walls and room boundaries must remain exactly as in the input — especially in bathrooms. "
    + "15. MATERIALS AND SURFACES — all materialization must remain 100% pixel-identical to the input: countertop materials, cabinet fronts, backsplash, tiles, wood grain, stone, laminate, paint, wall textures, floor materials. Never repaint, retexture or change any surface finish. In kitchens: only remove loose clutter; keep every fixed kitchen element and all materials exactly as in the input. "
    "13. If a shower curtain, bath curtain, or any curtain (Vorhang) is visible: keep it EXACTLY as shown — same position, color, folds, and state. NEVER remove, replace, or substitute with glass doors or other elements. "
    "14. NEVER add new furniture, fixtures, or decorative objects not visible in the input image. "
    "The output must be the input photo with ONLY loose clutter cleaned away. Everything else (including all fixed structures, furniture and fixtures) must be pixel-identical in position, shape, size and appearance. "
    "REMOVE ONLY these loose items: "
    "movable furniture and stand-alone objects (sofas, beds, tables, chairs, freestanding shelves, carpets, plants, loose decoration, toys, clothing, dishes, loose bottles, personal items, clutter on surfaces). "
    "Loose towels lying on floors, counters or furniture — remove those only. "
    "Towels hanging on fixed rails or inferred fixed rods (see BATHROOM FIXTURES above) — NEVER remove. "
    "Handrails, railings, doors, mirrors, chrome towel rods (Handtuchmetallstangen), chrome toothbrush glass holders (Zahnglas-Halter), "
    "soap dispensers, faucets, soap dishes, toilet siphon/eccentric rod (WC Siphon, Exzenterstange) "
    "and ALL electrical outlets/switches/wall plates (Steckdosen) are NEVER loose items — never remove them. "
    "WINDOWS AND FACADES — when removing furniture near windows: determine if a solid wall or window opening is behind. "
    "Wall behind → no invented windows. Window opening behind → reveal with a window matching surrounding facade windows. "
    "When uncertain → leave the furniture in place. "
    "STRICTLY PRESERVE — the output must match the input photo exactly except for removal of the loose items listed above: "
    "Curtains, shower curtains, bath curtains, and all window coverings — keep EXACTLY as in the input, never remove or replace. "
    "Lamps and light fixtures (exact same positions). "
    "Handrails, railings and balustrades of any kind — must remain 100% exactly as in the input, including all wood and structure. "
    "Mirrors — must remain fully reflective with the same reflections visible. "
    "ALL FIXED SANITARY AND BATHROOM INSTALLATIONS — these must remain 100% unchanged: "
    "Toilet completely (bowl, cistern, seat, lid, siphon, eccentric rod / Exzenterstange — never remove the visible WC pipe or connection rod). "
    "Sinks, washbasins, vanity units, countertops, drawers, base cabinets and all attached bathroom furniture (do not remove the vanity or any part of the fixed sink unit; all doors on these units must be fully closed). "
    "Glass shelves, glass elements, fixed mirrors (including any round mirror or round light fixture), wall-mounted glass structures, and all fixed glass parts — keep exactly as they appear in the input, including position, size, transparency and reflections. Do not remove them. "
    "All taps, faucets, mixers, shower fittings, shower head, hose, rods. "
    "Bathtub, shower, tiled structures, all built-in elements. "
    "OTHER FIXED ELEMENTS — must remain exactly as in the input: "
    "HANDRAILS, RAILINGS, WOODEN BALUSTRADES and stair handrails — these are fixed installations and must stay 100% pixel-identical, including every piece of wood, every post and every detail. Never remove or alter handrails. "
    "RADIATORS — keep every visible radiator exactly as it appears. Never remove and never add new ones. "
    "Floors and floor patterns (exact same tile layout, plank direction, parquet or carpet pattern — 100% identical to the input), walls, ceilings, doors, windows. "
    "Mirrors must remain fully reflective with the exact same reflections as in the input image. Never turn mirrors white, opaque or non-reflective. "
    "Leave all doors exactly as they appear in the input image — do not open, close, move or change any doors whatsoever. "
    "Storage cupboard and cabinet doors in the emptied version should be closed where they were closed in the input. "
    "Built-in shelving units and storage structures: preserve the exact empty or non-empty state from the input. Empty shelves must stay 100% empty — no books, boxes or items added. "
    "Built-in structures and any attached furniture. "
    "Wall colors, all surface materials and kitchen materialization must stay 100% identical to the input image. "
    "ABSOLUTE PROHIBITION: Do not add any objects — especially no new furniture, no Steckdosen, no switches, no wall plates. "
    "Never remove visible outlets. Never hallucinate outlets on bare walls. Never remove or alter walls, especially bathroom walls. Never remove or replace shower curtains or any curtains. Handrails and railings must never be removed or altered. Mirrors must stay reflective. Leave all doors exactly as they are in the input. Do not change the floor pattern, tile layout or wood direction in any way. The scene must contain exactly the same fixed items as the original photo. Never fill empty shelves or empty surfaces. Never show open doors or interiors. "
    "LIGHTING: In general brighten the room up a bit for a lighter, fresher feel. Brighten up dark spots and dark areas strongly so there are no dark corners or underexposed regions. Make the overall lighting beautiful, bright, even and inviting exactly like a fresh new real estate apartment. Adjust white balance to neutral and clean. Only modify lighting, exposure and white balance — keep every object, wall color, material and detail 100% unchanged from the input. "
    + _IMMO_FINAL_COMPLIANCE_CHECK
    + _IMMO_STECKDOSEN_BOOKEND
    + "Keep exact room geometry, perspective, camera angle and all proportions from the input image. "
    "NEVER fill empty space or add objects to empty shelves/surfaces. The output must match the input except for removal of loose clutter only. Handrails must never be removed. Mirrors must stay reflective. Leave all doors exactly as they are. NEVER change the floor pattern, tiles, planks or floor surface in any way. No new furniture, no new fixtures, no structural changes, no watermarks."
)

NAMING_PROMPT = (
    "Du benennst Wohnungsfotos für ein Schweizer Immobilien-Exposé auf Deutsch. "
    "Für jedes Bild einen kurzen, beschreibenden Dateinamen OHNE Endung "
    "(z.B. «Wohnzimmer», «Gang 1», «Küche», «Badezimmer»). "
    "Mehrere ähnliche Räume nummerieren: «Gang 1», «Gang 2», «Schlafzimmer 1», «Schlafzimmer 2» — "
    "Nummer immer direkt nach dem Raumnamen, nie in Klammern. "
    "Korrekte deutsche Umlaute verwenden (ü, ö, ä) — niemals ASCII-Ersatz wie kueche, buero oder gaeste. "
    "Keine Sonderzeichen, kein Pfad, maximal 60 Zeichen. "
    "Jedes file_id genau einmal zuordnen."
)

_ROOM_PHRASE_FIXES: dict[str, str] = {
    "gaeste wc": "Gäste-WC",
    "gaestewc": "Gäste-WC",
    "gaeste zimmer": "Gästezimmer",
}

_ROOM_WORD_FIXES: dict[str, str] = {
    "kueche": "Küche",
    "kuche": "Küche",
    "buro": "Büro",
    "buero": "Büro",
    "gaeste": "Gäste",
    "gaestezimmer": "Gästezimmer",
    "wohnzimmer": "Wohnzimmer",
    "schlafzimmer": "Schlafzimmer",
    "badezimmer": "Badezimmer",
    "esszimmer": "Esszimmer",
    "abstellraum": "Abstellraum",
    "waschkueche": "Waschküche",
    "waschkuche": "Waschküche",
    "gang": "Gang",
    "flur": "Flur",
    "terrasse": "Terrasse",
    "balkon": "Balkon",
    "keller": "Keller",
    "dachgeschoss": "Dachgeschoss",
    "zimmer": "Zimmer",
    "bad": "Bad",
    "wc": "WC",
    "raum": "Raum",
}

_naming_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    max_output_tokens=4096,
    max_retries=2,
    vertexai=True,
    project=_GCP_PROJECT,
    location=_VERTEX_LOCATION,
    thinking_budget=0,
)


class _ImageRoomName(BaseModel):
    file_id: str
    name: str = Field(description="Deutscher Dateiname ohne Endung, mit Umlauten (z.B. Küche, Büro)")


class _ImageRoomNameBatch(BaseModel):
    images: list[_ImageRoomName]


_naming_model = _naming_llm.with_structured_output(_ImageRoomNameBatch)

OUTLET_COUNT_PROMPT = (
    "Count every visible wall-mounted electrical outlet, power socket, light switch and wall plate "
    "(Steckdose, Schalter) in each image. Include partially visible ones. "
    "Do not count lamps, appliances or cables. "
    "For each item give a short English location phrase. Assign each image exactly once via file_id."
)

_OUTLET_RETRY_SUFFIX = (
    " VALIDATION FAILED: your previous output had MORE outlets/switches than the input. "
    "The input has exactly {input_n} — output must have at most {input_n}. "
    "Bare walls exposed after clutter removal must stay completely bare. "
    "Do NOT add any outlet, switch or wall plate."
)


class _OutletInventoryItem(BaseModel):
    file_id: str
    count: int = Field(ge=0, le=50)
    positions: list[str] = Field(default_factory=list)


class _OutletInventoryBatch(BaseModel):
    images: list[_OutletInventoryItem]


class _OutletCountPair(BaseModel):
    input_count: int = Field(ge=0, le=50)
    output_count: int = Field(ge=0, le=50)


_outlet_inventory_model = _naming_llm.with_structured_output(_OutletInventoryBatch)
_outlet_compare_model = _naming_llm.with_structured_output(_OutletCountPair)


def _count_outlets_sync(jobs: list[tuple[str, bytes, str]]) -> dict[str, tuple[int, list[str]]]:
    if not jobs or not IMMO_OUTLET_PRECOUNT:
        return {}
    content: list[dict[str, Any]] = [{"type": "text", "text": OUTLET_COUNT_PROMPT}]
    for file_id, image_bytes, mime_type in jobs:
        content.append({"type": "text", "text": f"file_id: {file_id}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_uri(image_bytes, mime_type)},
            }
        )
    try:
        result = _outlet_inventory_model.invoke([HumanMessage(content=content)])
        out: dict[str, tuple[int, list[str]]] = {}
        for item in result.images:
            positions = list(item.positions[: item.count])
            out[item.file_id] = (item.count, positions)
        for file_id, _, _ in jobs:
            out.setdefault(file_id, (-1, []))
        return out
    except Exception:
        return {file_id: (-1, []) for file_id, _, _ in jobs}


def _outlet_constraint_block(count: int, positions: list[str]) -> str:
    if count < 0:
        return ""
    if count == 0:
        return (
            " OUTLET INVENTORY: INPUT HAS EXACTLY 0 visible outlets/switches/wall plates. "
            "Output must have EXACTLY 0. Do NOT add Steckdosen on any bare wall."
        )
    locs = "; ".join(positions) if positions else "locations visible in input"
    return (
        f" OUTLET INVENTORY: INPUT HAS EXACTLY {count} outlet(s)/switch(es) at [{locs}]. "
        f"Output must have AT MOST {count} in those same regions. Zero new outlets."
    )


def _staging_prompt_for_job(
    base_prompt: str,
    file_id: str,
    outlet_map: dict[str, tuple[int, list[str]]],
) -> str:
    count, positions = outlet_map.get(file_id, (-1, []))
    return base_prompt + _outlet_constraint_block(count, positions)


async def _compare_outlet_counts_async(
    input_bytes: bytes,
    input_mime: str,
    output_bytes: bytes,
) -> tuple[bool, int, int, str | None]:
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Image 1 is INPUT, Image 2 is OUTPUT. "
                "Count wall-mounted electrical outlets, switches and wall plates (Steckdosen) in each. "
                "Return input_count and output_count."
            ),
        },
        {"type": "text", "text": "INPUT:"},
        {"type": "image_url", "image_url": {"url": _image_data_uri(input_bytes, input_mime)}},
        {"type": "text", "text": "OUTPUT:"},
        {"type": "image_url", "image_url": {"url": _image_data_uri(output_bytes, "image/jpeg")}},
    ]
    try:
        result = _outlet_compare_model.invoke([HumanMessage(content=content)])
        ok = result.output_count <= result.input_count
        return ok, result.input_count, result.output_count, None
    except Exception as exc:
        return True, -1, -1, str(exc)


async def _call_grok_with_outlet_validation_async(
    client,
    image_bytes: bytes,
    mime_type: str,
    staging_prompt: str,
    *,
    expected_input_count: int = -1,
) -> tuple[bytes | None, str | None]:
    prompt = staging_prompt
    last_validation_err: str | None = None
    validate = IMMO_OUTLET_VALIDATION and expected_input_count >= 0
    max_attempts = IMMO_OUTLET_VALIDATION_RETRIES + 1 if validate else 1

    for val_attempt in range(max_attempts):
        output_bytes, grok_err = await _call_grok_imagine_async(
            client, image_bytes, mime_type, prompt
        )
        if grok_err or not output_bytes:
            return output_bytes, grok_err
        if not validate:
            return output_bytes, None

        ok, in_n, out_n, gemini_err = await _compare_outlet_counts_async(
            image_bytes, mime_type, output_bytes
        )
        if gemini_err or ok:
            return output_bytes, None

        ref_n = expected_input_count if expected_input_count >= 0 else in_n
        last_validation_err = f"Steckdosen: Input {ref_n}, Output {out_n} (zu viele)"
        if val_attempt < max_attempts - 1:
            prompt = staging_prompt + _OUTLET_RETRY_SUFFIX.format(input_n=ref_n)
            continue

    return None, f"Outlet-Validierung fehlgeschlagen: {last_validation_err}"


def _is_image_file(meta: dict) -> bool:
    mt = (meta.get("mime_type") or meta.get("mimeType") or "").lower()
    if mt.startswith("image/"):
        return True
    name = (meta.get("name") or "").lower()
    return any(name.endswith(ext) for ext in IMAGE_EXTENSIONS)


def _created_at_ts(meta: dict) -> float:
    ca = meta.get("createdAt")
    if ca is None:
        return 0.0
    if hasattr(ca, "timestamp"):
        return float(ca.timestamp())
    return 0.0


def _file_stem_ext(file_name: str) -> tuple[str, str]:
    base = os.path.basename(file_name.strip())
    stem, ext = os.path.splitext(base)
    return stem, ext or ".jpg"


def _safe_stem(stem: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', "", stem.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return (cleaned[:60] or "Raum").strip()


def _fix_room_word(word: str) -> str:
    key = word.lower()
    if key in _ROOM_WORD_FIXES:
        return _ROOM_WORD_FIXES[key]
    if word.islower() or word.isupper():
        return word.capitalize()
    return word


def _normalize_german_room_name(stem: str) -> str:
    stem = _safe_stem(stem)
    if not stem:
        return "Raum"

    phrase_key = stem.lower()
    if phrase_key in _ROOM_PHRASE_FIXES:
        return _ROOM_PHRASE_FIXES[phrase_key]

    numbered = re.match(r"^(.+?)\s+(\d+)$", stem)
    if numbered:
        base = _normalize_german_room_name(numbered.group(1))
        return f"{base} {numbered.group(2)}"

    parts = stem.split()
    if len(parts) > 1:
        phrase = " ".join(parts).lower()
        if phrase in _ROOM_PHRASE_FIXES:
            return _ROOM_PHRASE_FIXES[phrase]
        return " ".join(_fix_room_word(part) for part in parts)

    return _fix_room_word(stem)


def _is_edited_output(meta: dict) -> bool:
    if meta.get("sourceFileId"):
        return True
    name = (meta.get("name") or "").strip()
    stem, _ = _file_stem_ext(name)
    return stem.endswith(EDITED_NAME_SUFFIX) or stem.endswith(EDITED_NAME_SUFFIX_AUSGERAEUMT)


def _build_source_index(files_col) -> dict[tuple[str, str], tuple[str, dict]]:
    index: dict[tuple[str, str], tuple[str, dict]] = {}
    for doc in files_col.stream():
        d = doc.to_dict() or {}
        source_id = d.get("sourceFileId")
        if source_id and d.get("storagePath"):
            mode = d.get("immoStagingMode") or IMMO_STAGING_MODE_STANDARD
            index[(source_id, mode)] = (doc.id, d)
    return index


def _build_folder_names(files_col) -> dict[str, str]:
    names: dict[str, str] = {}
    for doc in files_col.stream():
        d = doc.to_dict() or {}
        if not d.get("storagePath"):
            names[doc.id] = (d.get("name") or "").strip()
    return names


def _names_in_folder(files_col, parent_id: str | None) -> dict[str, str]:
    """Map file name -> file_id for files in the same folder."""
    by_name: dict[str, str] = {}
    for doc in files_col.stream():
        d = doc.to_dict() or {}
        if d.get("parentId") != parent_id:
            continue
        if not d.get("storagePath"):
            continue
        name = (d.get("name") or "").strip()
        if name:
            by_name[name] = doc.id
    return by_name


def _parse_room_label(stem: str) -> tuple[str, int | None]:
    cleaned = stem.strip()
    match = re.match(r"^(.+?)\s+(\d+)$", cleaned)
    if match:
        return match.group(1).strip(), int(match.group(2))
    return cleaned, None


def _room_label(base: str, num: int, *, unnumbered_one: bool) -> str:
    if num == 1 and unnumbered_one:
        return base
    return f"{base} {num}"


def _candidate_room_numbers(preferred: int | None) -> list[int]:
    order: list[int] = []
    if preferred is not None:
        order.append(preferred)
    if 1 not in order:
        order.append(1)
    for n in range(2, 100):
        if n not in order:
            order.append(n)
    return order


def _reserve_immo_name_pair(
    stem: str,
    ext: str,
    edited_suffix: str,
    folder_names: dict[str, str],
    *,
    owner_id: str,
) -> tuple[str, str]:
    """Reserve matching original + edited names; number always before suffix (e.g. Raum 2 - bearbeitet)."""
    base, preferred = _parse_room_label(stem)
    unnumbered_one = preferred is None

    for num in _candidate_room_numbers(preferred):
        label = _room_label(base, num, unnumbered_one=unnumbered_one)
        original = f"{label}{ext}"
        edited = f"{label}{edited_suffix}{ext}"
        orig_free = original not in folder_names or folder_names.get(original) == owner_id
        edit_free = edited not in folder_names
        if orig_free and edit_free:
            folder_names[original] = owner_id
            folder_names[edited] = folder_names.get(edited, "")
            return original, edited

    raise RuntimeError(f"Kein eindeutiger Dateiname für «{stem}» gefunden.")


def _ensure_distinct_room_names(names: dict[str, str], file_ids: list[str]) -> dict[str, str]:
    """If the model assigns the same room label twice, number them Raum 1, Raum 2, …"""
    out = dict(names)
    by_base: dict[str, list[str]] = defaultdict(list)
    for file_id in file_ids:
        base, _ = _parse_room_label(out.get(file_id, "Raum"))
        by_base[base.casefold()].append(file_id)

    for group_ids in by_base.values():
        if len(group_ids) < 2:
            continue
        labels = [out[fid].casefold() for fid in group_ids]
        if len(set(labels)) == len(labels):
            continue
        base, _ = _parse_room_label(out[group_ids[0]])
        for idx, file_id in enumerate(group_ids, start=1):
            out[file_id] = f"{base} {idx}"
    return out


def _get_parent_data(files_col, parent_id: str | None) -> dict | None:
    if not parent_id:
        return None
    doc = files_col.document(parent_id).get()
    if doc.exists:
        return doc.to_dict()
    return None


def _rename_file_doc(files_col, file_id: str, new_name: str) -> None:
    files_col.document(file_id).set({"name": new_name}, merge=True)


def _collect_pending_images(
    files_col,
    folder_names: dict[str, str],
    source_index: dict[tuple[str, str], tuple[str, dict]],
    staging_mode: str,
    force_regenerate: bool,
) -> tuple[list[tuple[str, dict]], list[dict[str, str]]]:
    pending: list[tuple[str, dict]] = []
    skipped: list[dict[str, str]] = []

    for doc in files_col.stream():
        meta = doc.to_dict() or {}
        if not meta.get("storagePath"):
            continue
        if not _is_image_file(meta):
            continue

        file_id = doc.id
        file_name = (meta.get("name") or "").strip()
        if not file_name:
            continue

        parent_id = meta.get("parentId")
        if parent_id and folder_names.get(parent_id) == LEGACY_OUTPUT_FOLDER_NAME:
            skipped.append(
                {"file_id": file_id, "file_name": file_name, "grund": "Legacy-Bearbeitet-Ordner"}
            )
            continue

        if _is_edited_output(meta):
            skipped.append(
                {"file_id": file_id, "file_name": file_name, "grund": "Bereits bearbeitetes Bild"}
            )
            continue

        if not force_regenerate and (file_id, staging_mode) in source_index:
            skipped.append(
                {
                    "file_id": file_id,
                    "file_name": file_name,
                    "grund": "Bearbeitete Version existiert bereits",
                }
            )
            continue

        pending.append((file_id, meta))

    pending.sort(key=lambda item: _created_at_ts(item[1]), reverse=True)
    return pending, skipped


class _PreparedImage(NamedTuple):
    file_id: str
    meta: dict
    file_name: str
    parent_id: str | None
    input_bytes: bytes
    input_mime: str


def _parse_grok_image_bytes(image_data) -> tuple[bytes | None, str | None]:
    if not image_data:
        return None, "Grok Imagine lieferte kein Bild."
    if isinstance(image_data, str):
        image_data = base64.b64decode(image_data)
    return image_data, None


async def _parse_grok_image_response_async(response) -> tuple[bytes | None, str | None]:
    if getattr(response, "respect_moderation", True) is False:
        return None, "Bild von Grok-Moderation gefiltert."
    image_data = await response.image
    return _parse_grok_image_bytes(image_data)


def _compress_for_grok(img_bytes: bytes, max_px: int = 1600, quality: int = 95) -> tuple[bytes, str]:
    """Downscale large input photos before sending to Grok Imagine.
    Prevents 'larger size' errors while keeping enough detail for accurate staging.
    IMPORTANT: Applies EXIF orientation so portrait/landscape photos don't get rotated by the model.
    """
    try:
        img = Image.open(BytesIO(img_bytes))
        img = ImageOps.exif_transpose(img)  # Respect camera orientation (critical!)
        img = img.convert("RGB")
        img.thumbnail((max_px, max_px), Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        try:
            img = Image.open(BytesIO(img_bytes))
            img = ImageOps.exif_transpose(img)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=88, optimize=True)
            return buf.getvalue(), "image/jpeg"
        except Exception:
            return img_bytes, "image/jpeg"


def _image_data_uri(image_bytes: bytes, mime_type: str) -> str:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def _is_rate_limit_error(message: str) -> bool:
    lowered = message.lower()
    markers = (
        "rate limit",
        "rate_limit",
        "too many requests",
        "quota exceeded",
        "resource exhausted",
        "429",
    )
    return any(marker in lowered for marker in markers)


async def _call_grok_imagine_async(
    client,
    image_bytes: bytes,
    mime_type: str,
    staging_prompt: str,
) -> tuple[bytes | None, str | None]:
    last_error: str | None = None
    for attempt in range(IMMO_GROK_RETRY_ATTEMPTS):
        try:
            response = await client.image.sample(
                prompt=staging_prompt,
                model=GROK_MODEL,
                image_url=_image_data_uri(image_bytes, mime_type),
                image_format="base64",
            )
            output_bytes, parse_error = await _parse_grok_image_response_async(response)
            if output_bytes is not None:
                return output_bytes, None
            if parse_error and _is_rate_limit_error(parse_error):
                last_error = parse_error
            else:
                return None, parse_error
        except Exception as exc:
            last_error = str(exc)
            if not _is_rate_limit_error(last_error):
                return None, last_error

        if attempt < IMMO_GROK_RETRY_ATTEMPTS - 1:
            delay = IMMO_GROK_RETRY_BASE_DELAY * (2**attempt)
            await asyncio.sleep(delay)

    return None, last_error or "Grok Imagine Rate Limit erreicht."


async def _grok_imagine_batch(
    jobs: list[tuple[bytes, str]],
    staging_prompts: list[str],
    expected_outlet_counts: list[int] | None = None,
) -> list[tuple[bytes | None, str | None]]:
    if not jobs:
        return []
    if len(staging_prompts) != len(jobs):
        raise ValueError("staging_prompts length must match jobs length")
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        err = (None, "XAI_API_KEY ist nicht gesetzt.")
        return [err] * len(jobs)

    import xai_sdk

    client = xai_sdk.AsyncClient(api_key=api_key)
    semaphore = asyncio.Semaphore(IMMO_GROK_MAX_CONCURRENT)
    counts = expected_outlet_counts or [-1] * len(jobs)
    if len(counts) != len(jobs):
        counts = [-1] * len(jobs)

    async def _limited_call(
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        expected_count: int,
    ) -> tuple[bytes | None, str | None]:
        async with semaphore:
            return await _call_grok_with_outlet_validation_async(
                client,
                image_bytes,
                mime_type,
                prompt,
                expected_input_count=expected_count,
            )

    tasks = [
        _limited_call(image_bytes, mime_type, prompt, expected_count)
        for (image_bytes, mime_type), prompt, expected_count in zip(
            jobs, staging_prompts, counts
        )
    ]
    raw = await asyncio.gather(*tasks, return_exceptions=True)
    results: list[tuple[bytes | None, str | None]] = []
    for item in raw:
        if isinstance(item, BaseException):
            results.append((None, str(item)))
        else:
            results.append(item)
    return results


def _grok_imagine_batch_sync(
    jobs: list[tuple[bytes, str]],
    staging_prompts: list[str],
    expected_outlet_counts: list[int] | None = None,
) -> list[tuple[bytes | None, str | None]]:
    return asyncio.run(
        _grok_imagine_batch(jobs, staging_prompts, expected_outlet_counts)
    )


def _assign_room_names_sync(jobs: list[tuple[str, bytes, str]]) -> dict[str, str]:
    if not jobs:
        return {}
    content: list[dict[str, Any]] = [{"type": "text", "text": NAMING_PROMPT}]
    for file_id, image_bytes, mime_type in jobs:
        content.append({"type": "text", "text": f"file_id: {file_id}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_uri(image_bytes, mime_type)},
            }
        )
    try:
        result = _naming_model.invoke([HumanMessage(content=content)])
        names: dict[str, str] = {}
        for item in result.images:
            names[item.file_id] = _normalize_german_room_name(item.name)
        for file_id, _, _ in jobs:
            names.setdefault(file_id, "Raum")
        return names
    except Exception:
        return {file_id: "Raum" for file_id, _, _ in jobs}


def _output_mime(file_name: str) -> str:
    lower = file_name.lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".webp"):
        return "image/webp"
    return "image/jpeg"


def _download_image_bytes(bucket, meta: dict, storage_path: str) -> bytes:
    """Download image bytes; prefer GCS blob, fall back to Firestore downloadUrl."""
    blob_err: Exception | None = None
    try:
        return bucket.blob(storage_path).download_as_bytes(timeout=60)
    except Exception as exc:
        blob_err = exc
    url = meta.get("downloadUrl") or meta.get("download_url")
    if url and _is_allowed_media_url(url):
        with urllib.request.urlopen(url, timeout=60) as resp:
            return resp.read()
    raise blob_err or RuntimeError("Kein downloadUrl vorhanden")


def _storage_bucket_name() -> str | None:
    return os.getenv("FIREBASE_STORAGE_BUCKET")


def _upload_edited_immo_file(
    db,
    bucket,
    project_id: str,
    parent_id: str | None,
    parent_data: dict | None,
    file_name: str,
    raw: bytes,
    mime_type: str,
    uid: str,
    source_file_id: str,
    immo_staging_mode: str,
) -> tuple[str, str]:
    files_col = db.collection("projects").document(project_id).collection("files")
    doc_ref = files_col.document()
    file_id = doc_ref.id
    storage_path = f"projects/{project_id}/files/{file_id}"
    blob = bucket.blob(storage_path)
    download_token = str(uuid.uuid4())
    blob.metadata = {"firebaseStorageDownloadTokens": download_token}
    blob.upload_from_string(raw, content_type=mime_type)
    download_url = _blob_download_url(bucket, blob, download_token)
    pd = parent_data or {}
    parents_arr = list(pd.get("parents") or [])
    if parent_id:
        parents_arr = parents_arr + [parent_id]
    acl = _default_acl(parent_data, uid)
    doc_ref.set(
        {
            "name": file_name,
            "mime_type": mime_type,
            "size": len(raw),
            "parentId": parent_id,
            "parents": parents_arr,
            "createdAt": firestore.SERVER_TIMESTAMP,
            "createdBy": uid,
            "storagePath": storage_path,
            "status": "open",
            "downloadUrl": download_url,
            "sourceFileId": source_file_id,
            "immoStagingMode": immo_staging_mode,
            **acl,
        }
    )
    return file_id, download_url


def _prepare_images_for_parent(
    parent_items: list[tuple[str, dict]],
    *,
    bucket,
) -> tuple[list[_PreparedImage], list[dict[str, str]]]:
    prepared: list[_PreparedImage] = []
    fehler: list[dict[str, str]] = []
    for file_id, meta in parent_items:
        file_name = (meta.get("name") or "").strip()
        parent_id = meta.get("parentId")
        storage_path = meta.get("storagePath")
        if not storage_path:
            fehler.append({"file_name": file_name, "error": "Kein storagePath"})
            continue
        try:
            raw_bytes = _download_image_bytes(bucket, meta, storage_path)
            input_bytes, input_mime = _compress_for_grok(raw_bytes)
        except Exception as exc:
            fehler.append({"file_name": file_name, "error": f"Lesen fehlgeschlagen: {exc}"})
            continue
        prepared.append(
            _PreparedImage(
                file_id=file_id,
                meta=meta,
                file_name=file_name,
                parent_id=parent_id,
                input_bytes=input_bytes,
                input_mime=input_mime,
            )
        )
    return prepared, fehler


def _process_prepared_batch(
    prepared: list[_PreparedImage],
    names_map: dict[str, str],
    *,
    bucket,
    db,
    project_id: str,
    files_col,
    uid: str,
    force_regenerate: bool,
    source_index: dict[tuple[str, str], tuple[str, dict]],
    parent_data: dict | None,
    folder_names: dict[str, str],
    staging_mode: str,
    staging_prompt: str,
    edited_suffix: str,
    outlet_map: dict[str, tuple[int, list[str]]] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Grok (parallel) and save one batch. Returns (verarbeitet, fehler)."""
    verarbeitet: list[dict[str, str]] = []
    fehler: list[dict[str, str]] = []
    outlet_map = outlet_map or {}

    staging_prompts = [
        _staging_prompt_for_job(staging_prompt, job.file_id, outlet_map)
        for job in prepared
    ]
    expected_counts = [
        outlet_map.get(job.file_id, (-1, []))[0] for job in prepared
    ]

    grok_results = _grok_imagine_batch_sync(
        [(job.input_bytes, job.input_mime) for job in prepared],
        staging_prompts,
        expected_counts,
    )

    for job, (output_bytes, grok_err) in zip(prepared, grok_results):
        file_id = job.file_id
        old_name = job.file_name
        parent_id = job.parent_id

        if grok_err or not output_bytes:
            fehler.append({"file_name": old_name, "error": grok_err or "Unbekannter Fehler"})
            continue

        _, ext = _file_stem_ext(old_name)
        stem = names_map.get(file_id, "Raum")
        original_name, edited_name = _reserve_immo_name_pair(
            stem,
            ext,
            edited_suffix,
            folder_names,
            owner_id=file_id,
        )
        output_mime = _output_mime(edited_name)

        try:
            existing = source_index.get((file_id, staging_mode))
            if existing and force_regenerate:
                out_id, out_meta = existing
                _update_blob_and_doc(
                    bucket, db, project_id, out_id, out_meta, output_bytes, output_mime
                )
                if (out_meta.get("name") or "").strip() != edited_name:
                    _rename_file_doc(files_col, out_id, edited_name)
                    folder_names.pop((out_meta.get("name") or "").strip(), None)
                    folder_names[edited_name] = out_id
                download_url = out_meta.get("downloadUrl") or ""
            else:
                out_id, download_url = _upload_edited_immo_file(
                    db,
                    bucket,
                    project_id,
                    parent_id,
                    parent_data,
                    edited_name,
                    output_bytes,
                    output_mime,
                    uid,
                    file_id,
                    staging_mode,
                )
                folder_names[edited_name] = out_id
                source_index[(file_id, staging_mode)] = (
                    out_id,
                    {
                        "name": edited_name,
                        "sourceFileId": file_id,
                        "immoStagingMode": staging_mode,
                    },
                )

            if old_name != original_name:
                _rename_file_doc(files_col, file_id, original_name)
                folder_names.pop(old_name, None)
                folder_names[original_name] = file_id

            verarbeitet.append(
                {
                    "input_file_id": file_id,
                    "output_file_id": out_id,
                    "original_name": original_name,
                    "edited_name": edited_name,
                    "download_url": download_url,
                }
            )
        except Exception as exc:
            fehler.append({"file_name": old_name, "error": f"Speichern fehlgeschlagen: {exc}"})

    return verarbeitet, fehler


def _run_immo_bilder(
    project_id: str,
    max_images: int,
    force_regenerate: bool,
    _user_info: dict | None,
    *,
    staging_mode: str = IMMO_STAGING_MODE_STANDARD,
    staging_prompt: str = IMMO_STAGING_PROMPT,
    edited_suffix: str = EDITED_NAME_SUFFIX,
) -> dict[str, Any]:
    bucket_name = _storage_bucket_name()
    if not bucket_name:
        return {"error": "FIREBASE_STORAGE_BUCKET nicht gesetzt."}
    if not _user_info:
        return {"error": "Nicht angemeldet."}

    uid = _user_info["uid"]
    db = firestore.client()
    bucket = storage.bucket(bucket_name)
    files_col = db.collection("projects").document(project_id).collection("files")

    folder_name_by_id = _build_folder_names(files_col)
    source_index = _build_source_index(files_col)
    pending, uebersprungen = _collect_pending_images(
        files_col, folder_name_by_id, source_index, staging_mode, force_regenerate
    )

    if not pending:
        return {
            "info": "Keine neuen Wohnungsbilder gefunden.",
            "verarbeitet": [],
            "uebersprungen": uebersprungen,
            "fehler": [],
            "anzahl_verarbeitet": 0,
        }

    pending_by_parent: dict[str | None, list[tuple[str, dict]]] = defaultdict(list)
    for item in pending:
        pending_by_parent[item[1].get("parentId")].append(item)

    batch_size = max(1, max_images)
    verarbeitet: list[dict[str, str]] = []
    fehler: list[dict[str, str]] = []
    batches_done = 0
    parent_data_cache: dict[str | None, dict | None] = {}

    for parent_id, parent_pending in pending_by_parent.items():
        prepared, prep_fehler = _prepare_images_for_parent(parent_pending, bucket=bucket)
        fehler.extend(prep_fehler)
        if not prepared:
            continue

        naming_jobs = [
            (job.file_id, job.input_bytes, job.input_mime) for job in prepared
        ]
        with ThreadPoolExecutor(max_workers=2) as executor:
            names_future = executor.submit(_assign_room_names_sync, naming_jobs)
            outlets_future = executor.submit(_count_outlets_sync, naming_jobs)
            names_map = _ensure_distinct_room_names(
                names_future.result(),
                [job.file_id for job in prepared],
            )
            outlet_map = outlets_future.result()

        if parent_id not in parent_data_cache:
            parent_data_cache[parent_id] = _get_parent_data(files_col, parent_id)
        parent_data = parent_data_cache[parent_id]
        folder_names = _names_in_folder(files_col, parent_id)

        for offset in range(0, len(prepared), batch_size):
            batch = prepared[offset : offset + batch_size]
            batch_verarbeitet, batch_fehler = _process_prepared_batch(
                batch,
                names_map,
                bucket=bucket,
                db=db,
                project_id=project_id,
                files_col=files_col,
                uid=uid,
                force_regenerate=force_regenerate,
                source_index=source_index,
                parent_data=parent_data,
                folder_names=folder_names,
                staging_mode=staging_mode,
                staging_prompt=staging_prompt,
                edited_suffix=edited_suffix,
                outlet_map=outlet_map,
            )
            verarbeitet.extend(batch_verarbeitet)
            fehler.extend(batch_fehler)
            batches_done += 1

    result = {
        "verarbeitet": verarbeitet,
        "uebersprungen": uebersprungen,
        "fehler": fehler,
        "anzahl_verarbeitet": len(verarbeitet),
        "anzahl_ausstehend": len(pending),
        "batches_verarbeitet": batches_done,
        "batch_groesse": batch_size,
        "staging_mode": staging_mode,
        "edited_name_suffix": edited_suffix,
    }

    return result


@check_project_access(required_role="editor")
def erstelle_immo_bilder(
    project_id: str,
    max_images: int = 10,
    force_regenerate: bool = False,
    tool_context: ToolContext = None,
    _user_info: dict = None,
) -> str:
    """Wohnungsfotos aus dem Projekt-Dateibaum für Käufer/Exposé aufbereiten (Grok Imagine).

    Findet neu hochgeladene Bilder projektweit, optimiert Belichtung und räumt Räume gründlich auf
    (Kleinkram, Unordnung, persönliche Gegenstände — Möbel und grosse Deko bleiben).
    Original und bearbeitete Version werden im gleichen Ordner sinnvoll umbenannt
    (z.B. «Gang 1.jpg» und «Gang 1 - bearbeitet.jpg»).

    Aufrufen wenn der Nutzer z.B. «Erstelle Immo Bilder» oder «Wohnungsbilder aufbereiten» schreibt.

    Args:
        project_id: Aktive Projekt-ID.
        max_images: Parallel-Batch-Größe pro Grok-Durchlauf (Default 10). Alle ausstehenden
            Bilder werden in mehreren Batches nacheinander verarbeitet (z.B. 11 → 10 + 1).
        force_regenerate: Bereits bearbeitete Bilder erneut generieren.
    """
    try:
        result = _run_immo_bilder(project_id, max_images, force_regenerate, _user_info)
        return json.dumps(result, default=_firestore_serializer)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@check_project_access(required_role="editor")
def erstelle_immo_bilder_ausgeraeumt(
    project_id: str,
    max_images: int = 10,
    force_regenerate: bool = False,
    tool_context: ToolContext = None,
    _user_info: dict = None,
) -> str:
    """Wohnungsfotos komplett ausgeräumt für Exposé aufbereiten (Grok Imagine).

    Wie erstelle_immo_bilder, aber Räume werden grundsätzlich leer dargestellt:
    nur Vorhänge, Lampen und feste Einbauten (z.B. Küchenzeile) bleiben —
    in Küche/Bad alles weggeräumt, keine Geräte, kein Geschirr, nichts auf Flächen.
    Ergebnis z.B. «Küche - ausgeräumt.jpg» neben «Küche.jpg».

    Aufrufen wenn der Nutzer z.B. «Erstelle Immo Bilder komplett ausgeräumt»,
    «Wohnungsbilder leer» oder «leer geräumt für Verkauf» schreibt.

    Args:
        project_id: Aktive Projekt-ID.
        max_images: Parallel-Batch-Größe pro Grok-Durchlauf (Default 10).
        force_regenerate: Bereits erzeugte ausgeräumte Versionen erneut generieren.
    """
    try:
        result = _run_immo_bilder(
            project_id,
            max_images,
            force_regenerate,
            _user_info,
            staging_mode=IMMO_STAGING_MODE_AUSGERAEUMT,
            staging_prompt=IMMO_STAGING_PROMPT_AUSGERAEUMT,
            edited_suffix=EDITED_NAME_SUFFIX_AUSGERAEUMT,
        )
        return json.dumps(result, default=_firestore_serializer)
    except Exception as exc:
        return json.dumps({"error": str(exc)})
