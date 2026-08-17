"""Eisenlisten: PDFs in Ordner «Eisenlisten», Index-CSV, DK/StB, Gesamttotal kg, Vergleich Vertrag."""

from __future__ import annotations

import io
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

from firebase_admin import firestore, storage
from google.adk.tools.tool_context import ToolContext
from pypdf import PdfReader

from .eisenlisten_parse import (
    build_file_csv_rows,
    gesamttotal_from_file_rows,
    parse_index_csv,
    render_index_csv,
)
from common.access import _firestore_serializer, check_project_access
from common.env import FIREBASE_STORAGE_BUCKET
from common.history import all_user_media

bucket_name = FIREBASE_STORAGE_BUCKET

INDEX_FILENAME = "eisenliste_index.csv"
FOLDER_NAME = "Eisenlisten"


def _pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    parts: list[str] = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts)


def _collect_chat_pdfs(tool_context: ToolContext, file_names: list[str] | None) -> list[tuple[str, bytes, str]]:
    """Return list of (filename, raw bytes, mime)."""
    if file_names is not None and len(file_names) == 0:
        return []
    out: list[tuple[str, bytes, str]] = []
    for part in all_user_media(tool_context, mime_prefix="application/pdf"):
        part_name = part.filename or ""
        if file_names is not None and part_name not in file_names:
            continue
        safe_name = os.path.basename(part_name) if part_name else "dokument.pdf"
        out.append((safe_name, part.data, part.mime_type))
    return out


def _find_eisenlisten_folder(files_col) -> tuple[str | None, dict | None]:
    for doc in files_col.stream():
        d = doc.to_dict() or {}
        if d.get("name") != FOLDER_NAME:
            continue
        if d.get("parentId") is not None:
            continue
        if d.get("storagePath"):
            continue
        return doc.id, d
    return None, None


def _find_child_by_name(files_col, parent_id: str, name: str) -> tuple[str | None, dict | None]:
    for doc in files_col.stream():
        d = doc.to_dict() or {}
        if d.get("parentId") == parent_id and d.get("name") == name:
            return doc.id, d
    return None, None


def _list_pdf_files_in_folder(files_col, folder_id: str) -> list[tuple[str, dict]]:
    found: list[tuple[str, dict]] = []
    for doc in files_col.stream():
        d = doc.to_dict() or {}
        if d.get("parentId") != folder_id:
            continue
        if not d.get("storagePath"):
            continue
        fname = (d.get("name") or "").strip()
        if fname == INDEX_FILENAME:
            continue
        mt = (d.get("mime_type") or d.get("mimeType") or "").lower()
        if "pdf" in mt or fname.lower().endswith(".pdf"):
            found.append((doc.id, d))
    return found


def _pdfs_by_name_in_folder(files_col, folder_id: str) -> dict[str, tuple[str, dict]]:
    by_name: dict[str, tuple[str, dict]] = {}
    for fid, meta in _list_pdf_files_in_folder(files_col, folder_id):
        name = (meta.get("name") or "").strip()
        if name:
            by_name[name] = (fid, meta)
    return by_name


def _file_rows_to_ui(file_rows: list[dict[str, str]], fid: str, fallback_name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    kg_doc = gesamttotal_from_file_rows(file_rows)
    for r in file_rows:
        stueck_raw = (r.get("Stück") or "").strip()
        hoehe_raw = (r.get("Höhe (cm)") or "").strip()
        laenge_raw = (r.get("Gesamtlänge (m)") or "").strip()
        stueck = int(stueck_raw) if stueck_raw.isdigit() else None
        hoehe = int(hoehe_raw) if hoehe_raw.isdigit() else None
        laenge: float | None = None
        if laenge_raw:
            try:
                laenge = float(laenge_raw.replace(",", "."))
            except ValueError:
                laenge = None
        out.append(
            {
                "file_id": fid,
                "file_name": r.get("Dateiname") or fallback_name,
                "typ": (r.get("Typ") or "").strip() or None,
                "stueck": stueck,
                "hoehe_cm": hoehe,
                "gesamtlaenge_m": laenge,
                "fuss": (r.get("Fuss") or "").strip() or None,
                "gesamttotal_kg": kg_doc,
                "notes": (r.get("Hinweis") or "").strip() or None,
            }
        )
    return out


def _default_acl(parent_data: dict | None, uid: str) -> dict[str, Any]:
    pr = parent_data or {}
    role_r = pr.get("roleAllowedRead") or ["admin", "editor"]
    role_w = pr.get("roleAllowedWrite") or ["admin", "editor"]
    u_r = list(dict.fromkeys([*(pr.get("userAllowedRead") or []), uid]))
    u_w = list(dict.fromkeys([*(pr.get("userAllowedWrite") or []), uid]))
    return {
        "roleAllowedRead": role_r,
        "roleAllowedWrite": role_w,
        "userAllowedRead": u_r,
        "userAllowedWrite": u_w,
    }


def _blob_download_url(bucket, blob, download_token: str) -> str:
    """Firebase-style download URL with access token (works on emulator and production)."""
    encoded_path = quote(blob.name, safe="")
    emulator = os.getenv("STORAGE_EMULATOR_HOST") or os.getenv("FIREBASE_STORAGE_EMULATOR_HOST")
    if emulator:
        origin = emulator if emulator.startswith("http") else f"http://{emulator}"
        origin = origin.rstrip("/")
    else:
        origin = "https://firebasestorage.googleapis.com"
    return f"{origin}/v0/b/{bucket.name}/o/{encoded_path}?alt=media&token={download_token}"


def _upload_file_under_parent(
    db, bucket, project_id: str, parent_id: str, parent_data: dict | None,
    file_name: str, raw: bytes, mime_type: str, uid: str,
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
    parents_arr = list(pd.get("parents") or []) + [parent_id]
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
            **acl,
        }
    )
    return file_id, download_url


def _update_blob_and_doc(bucket, db, project_id: str, doc_id: str, file_data: dict, raw: bytes, mime_type: str) -> None:
    path = file_data.get("storagePath")
    if not path:
        raise ValueError("storagePath fehlt für Index-Datei.")
    blob = bucket.blob(path)
    blob.upload_from_string(raw, content_type=mime_type)
    files_col = db.collection("projects").document(project_id).collection("files")
    files_col.document(doc_id).set({"size": len(raw), "mime_type": mime_type}, merge=True)


def _run_eisenlisten_sync(
    project_id: str,
    vertrag_kg: float | None,
    file_names: list[str] | None,
    force_rescan: bool,
    tool_context: ToolContext,
    _user_info: dict | None,
) -> dict[str, Any]:
    if not bucket_name:
        return {"error": "FIREBASE_STORAGE_BUCKET nicht gesetzt."}
    if not _user_info:
        return {"error": "Nicht angemeldet."}
    uid = _user_info["uid"]
    db = firestore.client()
    bucket = storage.bucket(bucket_name)
    files_col = db.collection("projects").document(project_id).collection("files")

    folder_id, folder_data = _find_eisenlisten_folder(files_col)
    if not folder_id:
        folder_ref = files_col.document()
        folder_id = folder_ref.id
        acl = _default_acl(None, uid)
        folder_ref.set(
            {
                "name": FOLDER_NAME,
                "parentId": None,
                "parents": [],
                "createdAt": firestore.SERVER_TIMESTAMP,
                "createdBy": uid,
                **acl,
            }
        )
        folder_data = folder_ref.get().to_dict()

    warnungen: list[str] = []
    bereits_gespeichert: list[dict[str, str]] = []
    existing_by_name = _pdfs_by_name_in_folder(files_col, folder_id)

    index_id, index_data = _find_child_by_name(files_col, folder_id, INDEX_FILENAME)
    index_rows: dict[str, list[dict[str, str]]] = {}
    if index_id and index_data and index_data.get("storagePath"):
        try:
            blob = bucket.blob(index_data["storagePath"])
            idx_bytes = blob.download_as_bytes(timeout=60)
            index_rows = parse_index_csv(idx_bytes.decode("utf-8"))
        except Exception as e:
            warnungen.append(f"Index-CSV lesen fehlgeschlagen, neu aufgebaut: {e}")
            index_rows = {}

    chat_pdfs = _collect_chat_pdfs(tool_context, file_names)
    uploaded: list[tuple[str, str]] = []
    for fname, raw, mime in chat_pdfs:
        safe = os.path.basename(fname)
        if not safe or "\x00" in safe:
            warnungen.append(f"Ungültiger Dateiname übersprungen: {fname!r}")
            continue
        if safe in existing_by_name:
            fid, _ = existing_by_name[safe]
            bereits_gespeichert.append({"file_id": fid, "file_name": safe})
            warnungen.append(
                f"{safe}: bereits im Ordner «{FOLDER_NAME}» — nicht erneut gespeichert, Index unverändert."
            )
            continue
        try:
            fid, _ = _upload_file_under_parent(
                db, bucket, project_id, folder_id, folder_data, safe, raw, mime or "application/pdf", uid
            )
            uploaded.append((fid, safe))
            existing_by_name[safe] = (fid, {"name": safe, "storagePath": f"projects/{project_id}/files/{fid}"})
        except Exception as e:
            warnungen.append(f"Upload fehlgeschlagen ({safe}): {e}")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    pdf_files = _list_pdf_files_in_folder(files_col, folder_id)
    to_parse: list[tuple[str, dict]] = []
    for fid, meta in pdf_files:
        if force_rescan or fid not in index_rows:
            to_parse.append((fid, meta))

    for fid, meta in to_parse:
        try:
            raw = bucket.blob(meta["storagePath"]).download_as_bytes(timeout=60)
            file_rows, row_warn = build_file_csv_rows(fid, meta.get("name") or "", _pdf_text(raw), now_iso)
            index_rows[fid] = file_rows
            warnungen.extend(row_warn)
        except Exception as e:
            warnungen.append(f"{meta.get('name', fid)}: Parse-Fehler {e}")

    csv_changed = bool(uploaded) or bool(to_parse)
    if csv_changed:
        csv_body = render_index_csv(index_rows)
        csv_bytes = csv_body.encode("utf-8")
        try:
            if index_id and index_data:
                _update_blob_and_doc(bucket, db, project_id, index_id, index_data, csv_bytes, "text/csv; charset=utf-8")
            else:
                fid_idx, _ = _upload_file_under_parent(
                    db, bucket, project_id, folder_id, folder_data, INDEX_FILENAME, csv_bytes, "text/csv; charset=utf-8", uid
                )
                index_id = fid_idx
        except Exception as e:
            return {"error": f"Index-CSV speichern fehlgeschlagen: {e}"}

    summe = 0.0
    table_rows: list[dict[str, Any]] = []
    counted_kg: set[str] = set()
    for fid, meta in pdf_files:
        file_rows = index_rows.get(fid)
        if not file_rows:
            continue
        kg_doc = gesamttotal_from_file_rows(file_rows)
        if kg_doc is not None and fid not in counted_kg:
            summe += kg_doc
            counted_kg.add(fid)
        table_rows.extend(_file_rows_to_ui(file_rows, fid, meta.get("name") or ""))

    quote_percent: float | None = None
    differenz_kg: float | None = None
    if vertrag_kg is not None and vertrag_kg > 0:
        quote_percent = round(100.0 * summe / vertrag_kg, 2)
        differenz_kg = round(summe - vertrag_kg, 4)

    return {
        "eisenlisten_folder_id": folder_id,
        "index_file_id": index_id,
        "summe_kg": round(summe, 4),
        "vertrag_kg": vertrag_kg,
        "quote_percent": quote_percent,
        "differenz_kg": differenz_kg,
        "zeilen": table_rows,
        "warnungen": warnungen,
        "hochgeladen": uploaded,
        "bereits_gespeichert": bereits_gespeichert,
    }


@check_project_access(required_role="editor")
def eisenlisten_sync(
    project_id: str,
    vertrag_kg: float | None = None,
    file_names: list[str] | None = None,
    force_rescan: bool = False,
    tool_context: ToolContext = None,
    _user_info: dict = None,
) -> str:
    """Eisenlisten-PDFs im Ordner «Eisenlisten»: DK/StB-Zeilen + Gesamttotal kg, deutsche Index-CSV.

    PDFs können im Chat angehängt sein; gespeichert wird unter dem Projektordner «Eisenlisten».
    Bereits vorhandene Dateinamen werden nicht erneut hochgeladen und ändern den Index nicht.
    Pro PDF: Distanzkorb- und Stellbügel-Zeilen (Stück, Höhe, Gesamtlänge, Fuss) plus Gesamttotal kg.
    Optional: vertrag_kg für Quote (Summe/Vertrag) und Differenz in kg.
    file_names: nur diese Anhänge aus dem letzten Nutzer-Message-Block (sonst alle PDF-Anhänge dort).
    force_rescan: alle PDFs im Ordner erneut parsen (langsamer).
    """
    try:
        result = _run_eisenlisten_sync(project_id, vertrag_kg, file_names, force_rescan, tool_context, _user_info)
        return json.dumps(result, default=_firestore_serializer)
    except Exception as e:
        return json.dumps({"error": str(e)})
