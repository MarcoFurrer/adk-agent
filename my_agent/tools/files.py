import asyncio
import base64
import os
from datetime import datetime, timedelta
import json
from urllib.parse import urlparse

from firebase_admin import firestore, storage
from google.adk.tools.tool_context import ToolContext

from common.access import _firestore_serializer, check_project_access
from common.env import FIREBASE_STORAGE_BUCKET
from common.history import all_user_media

bucket_name = FIREBASE_STORAGE_BUCKET


def display_report(text: str) -> str:
    """Markdown-Bericht in der UI anzeigen.
    Args:
        text: Der Markdown-Inhalt.
    """
    # Structured return — frontend renders a markdown-editor card keyed off this
    # tool's name, replacing the old push_ui_message("markdown_editor", ...) call.
    payload = {"text": text}
    return json.dumps(payload)


@check_project_access(required_role="viewer")
def list_files(project_id: str, tool_context: ToolContext = None, _user_info: dict = None) -> str:
    """Alle Dateien (Dokumente, PDFs, Bilder) eines Projekts auflisten.

    Nutze dies wenn der Nutzer fragt, welche Dateien vorhanden sind, oder um die file_id
    für read_file zu ermitteln. Auch nötig im Massvergleich-Workflow, wenn das PDF nicht
    im Chat angehängt ist sondern in den Projektdateien liegt.

    WICHTIG: PDFs die im Chat hochgeladen werden, sind DIREKT im Kontext sichtbar —
    dafür ist KEIN list_files + read_file nötig.
    """
    db = firestore.client()
    files = db.collection("projects").document(project_id).collection("files").get()

    accessible_files = []
    for file_doc in files:
        file_data = file_doc.to_dict()
        file_data["id"] = file_doc.id
        if _user_info and _user_info["uid"] in file_data.get("usersBlocked", []):
            continue
        if _user_info and _user_info["role"] in file_data.get("rolesBlocked", []):
            continue
        accessible_files.append(file_data)

    return json.dumps(accessible_files, default=_firestore_serializer)


@check_project_access(required_role="viewer")
def read_file(project_id: str, file_id: str, tool_context: ToolContext = None, _user_info: dict = None) -> str:
    """Datei aus den Projektdateien lesen (Metadaten + Inhalt als base64).

    NUR für Dateien verwenden die bereits in den Projektdateien gespeichert sind.
    PDFs die der Nutzer im Chat hochlädt, sind DIREKT im Kontext sichtbar — dafür
    KEIN read_file aufrufen!

    Workflow für PDF-Analyse aus Projektdateien:
    1. list_files aufrufen um die file_id zu finden.
    2. read_file(project_id, file_id) aufrufen.
    3. Inhalt analysieren / zusammenfassen.
    """
    db = firestore.client()
    storage_client = storage.bucket(bucket_name)
    file_doc = (
        db.collection("projects")
        .document(project_id)
        .collection("files")
        .document(file_id)
        .get()
    )
    if not file_doc.exists:
        return json.dumps({"error": f"File '{file_id}' not found in project '{project_id}'."})

    file_data = file_doc.to_dict()

    if not _user_info:
        return json.dumps({"error": "Access denied. Authentication required to access this file."})

    if _user_info["uid"] in file_data.get("usersBlocked", []):
        return json.dumps({"error": "Access denied. You are blocked from accessing this file."})

    if _user_info["role"] in file_data.get("rolesBlocked", []):
        return json.dumps({"error": "Access denied. Your role is blocked from accessing this file."})

    try:
        storage_path = file_data.get("storagePath")
        if not storage_path:
            return json.dumps({"error": f"Storage path not found for file '{file_id}'."})

        blob = storage_client.blob(storage_path)
        mime_type = file_data.get("mimeType")
        if not mime_type:
            blob.reload()
            mime_type = blob.content_type

        content_bytes = blob.download_as_bytes(timeout=15)
        base64_data = base64.b64encode(content_bytes).decode("utf-8")

        return json.dumps([
            {"type": "media", "mime_type": mime_type, "data": base64_data}
        ], default=_firestore_serializer)
    except Exception as e:
        return json.dumps({"error": f"Failed to download file from storage: {str(e)}"})


def _is_allowed_media_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    hostname = parsed.hostname or ""
    return (
        hostname == "firebasestorage.googleapis.com"
        or hostname.endswith(".googleapis.com")
        or hostname == "localhost"
        or hostname == "127.0.0.1"
    )


@check_project_access(required_role="editor")
async def upload_file(
    project_id: str,
    file_name: str,
    tool_context: ToolContext = None,
    _user_info: dict = None,
) -> str:
    """Upload a file to Firebase Storage.
    Looks for the file among recent chat attachments by name.
    Args:
        project_id: ID of the project
        file_name: Name of the file
    """
    content_bytes = None
    mime_type = "application/octet-stream"
    for part in all_user_media(tool_context):
        if part.filename == file_name:
            content_bytes = part.data
            mime_type = part.mime_type
            break

    if content_bytes is None:
        return json.dumps({"error": f"File '{file_name}' not found in chat history."})

    def perform_upload():
        try:
            storage_client = storage.bucket(bucket_name)
            db = firestore.client()

            safe_name = os.path.basename(file_name)
            if not safe_name or "\x00" in safe_name:
                raise ValueError(f"Invalid file name: {file_name!r}")
            storage_path = f"projects/{project_id}/files/{safe_name}"

            blob = storage_client.blob(storage_path)
            blob.upload_from_string(content_bytes, content_type=mime_type)
            download_url = blob.generate_signed_url(timedelta(days=3650))

            db.collection("projects").document(project_id).collection("files").document(file_name).set({
                "name": file_name,
                "mimeType": mime_type,
                "createdAt": datetime.utcnow(),
                "uploadedAt": datetime.utcnow(),
                "storagePath": blob.name,
                "downloadUrl": download_url,
                "status": "open",
                "rolesBlocked": [],
                "usersBlocked": [],
            })
            return json.dumps({
                "fileName": file_name,
                "mimeType": mime_type,
                "projectId": project_id,
                "downloadUrl": download_url,
                "status": "uploaded",
            })
        except Exception as e:
            return json.dumps({"error": f"Upload failed: {str(e)}"})

    return await asyncio.to_thread(perform_upload)


# --- Concrete AI edited image save helper (shared, used by image_generation for sibling storage)
# Re-uses patterns from immo_bilder._upload_edited_immo_file + _names_in_folder to avoid duplication/sl op
def save_edited_image_result(
    project_id: str,
    parent_id: str | None,
    source_project_file_id: str | None,
    source_file_name: str | None,
    raw: bytes,
    mime_type: str,
    uid: str,
) -> dict | None:
    """Save AI-edited image result as sibling in same parent folder.
    Name: <stem> - bearbeitet.<ext> (dedup numbered).
    Returns file info or None on failure.
    """
    if not project_id or not raw:
        return None
    if not uid:
        uid = "system"
    try:
        from firebase_admin import firestore as fb, storage as fs
        import os as _os
        import uuid as _uuid
        from .eisenlisten import _blob_download_url as _blob_dl
        db = fb.client()
        bkt_name = _os.getenv("FIREBASE_STORAGE_BUCKET")
        if not bkt_name:
            return None
        bucket = fs.bucket(bkt_name)
        files_col = db.collection("projects").document(project_id).collection("files")

        existing = set()
        query = files_col.where("parentId", "==", parent_id).stream()
        for ddoc in query:
            dd = ddoc.to_dict() or {}
            if dd.get("storagePath"):
                nm = (dd.get("name") or "").strip()
                if nm:
                    existing.add(nm)

        base = source_file_name or "image.jpg"
        st, ex = _os.path.splitext(base)
        st = st.rsplit(" - bearbeitet", 1)[0]
        bn = f"{st} - bearbeitet"
        fname = None
        for kk in range(100):
            cand = bn + ("" if kk == 0 else f" {kk}") + (ex or ".jpg")
            if cand not in existing:
                fname = cand
                break
        if not fname:
            fname = bn + (ex or ".jpg")

        fid = files_col.document().id
        spath = f"projects/{project_id}/files/{fid}"
        bl = bucket.blob(spath)
        tok = str(_uuid.uuid4())
        bl.metadata = {"firebaseStorageDownloadTokens": tok}
        bl.upload_from_string(raw, content_type=mime_type)
        dl = _blob_dl(bucket, bl, tok)

        pdat = None
        if parent_id:
            try:
                pdat = files_col.document(parent_id).get().to_dict()
            except Exception:
                pass
        pars = list((pdat or {}).get("parents") or [])
        if parent_id:
            pars.append(parent_id)
        pd0 = pdat or {}
        acls = {
            "roleAllowedRead": pd0.get("roleAllowedRead") or ["admin", "editor"],
            "roleAllowedWrite": pd0.get("roleAllowedWrite") or ["admin", "editor"],
            "userAllowedRead": list(dict.fromkeys([*(pd0.get("userAllowedRead") or []), uid])),
            "userAllowedWrite": list(dict.fromkeys([*(pd0.get("userAllowedWrite") or []), uid])),
        }

        files_col.document(fid).set({
            "name": fname,
            "mime_type": mime_type,
            "size": len(raw),
            "parentId": parent_id,
            "parents": pars,
            "createdAt": fb.SERVER_TIMESTAMP,
            "createdBy": uid,
            "storagePath": spath,
            "status": "open",
            "downloadUrl": dl,
            "sourceFileId": source_project_file_id,
            **acls,
        })

        return {"fileId": fid, "name": fname, "downloadUrl": dl, "parentId": parent_id}
    except Exception:
        return None
