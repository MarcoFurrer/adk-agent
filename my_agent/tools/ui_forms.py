import json
from datetime import datetime

from google.adk.tools.tool_context import ToolContext
from pydantic import BaseModel, Field

from common.history import latest_user_media_refs

# ---------------------------------------------------------------------------
# propose_tasks
# ---------------------------------------------------------------------------

class TaskProposalInput(BaseModel):
    name: str = Field(min_length=1)
    start_date: datetime
    end_date: datetime
    assigned_to: str | None = None
    attached_files: list[str] = Field(default_factory=list)
    description: str | None = None
    location: str | None = None
    code: str | None = None
    trade: str | None = None
    priority: str = "normal"
    task_type: str = "task"


def propose_tasks(
    initialTasks: list[TaskProposalInput],
    project_id: str,
    tool_context: ToolContext,
) -> str:
    """Erstelle Mängel- oder Aufgabenliste für Baustelleninspektionen.

    Rufe dieses Tool SOFORT und DIREKT auf bei Aufforderungen wie "erstelle Mängelliste",
    "Mängel erfassen", etc. KEINE separate Bildanalyse vorher, KEINE Nachfrage nach
    Bestätigung. Analysiere Bilder direkt im Tool-Aufruf.

    Fehlende Daten — plausible Annahmen treffen:
    - Datum: IMMER zuerst get_current_datetime aufrufen um das aktuelle Datum zu kennen.
    - start_date: heute T00:00:00. end_date: heute+7 T23:59:00.
    - "bis am X" / "bis zum X": end_date = X T23:59:00 (Ende des Tages, NIEMALS T00:00 oder T00:01).
    - Ort: Aus Bild/Kontext ableiten ("Wand", "Decke", "Fassade") oder "Baustelle allgemein".
    - Gewerk: Riss → "Maler/Gipser", Wasser → "Sanitär/Dachdecker", sonst "Bau allgemein".
    - Priorität: Standard "normal"; "high" bei Wasser-/Sicherheitsproblemen.

    Bilder: Genau EIN Task pro hochgeladenem Bild. Reihenfolge im initialTasks-Array MUSS der
    Bildreihenfolge entsprechen. attached_files: Storage-URLs als list[str] (keine base64).

    WICHTIG project_id: Muss IMMER gesetzt sein. NIEMALS den Nutzer nach der Projekt-ID oder
    dem Projektnamen fragen. Immer zuerst list_my_projects aufrufen, dann propose_tasks mit
    der ermittelten project_id aufrufen. Wenn der Nutzer "dieses Projekt" oder ähnliches sagt,
    list_my_projects aufrufen und das passendste Projekt wählen.
    """
    resolved_project_id = project_id or (tool_context.state or {}).get("project_id") or ""
    if not resolved_project_id:
        return json.dumps({
            "error": "project_id is required but was not provided.",
            "action": "Call list_my_projects to get the project ID, then retry propose_tasks with the correct project_id. Do NOT ask the user for the project ID.",
        })

    try:
        chat_media_refs = latest_user_media_refs(tool_context)
        chat_media_ref_by_name = {item["name"]: item["file_ref"] for item in chat_media_refs}

        for task in initialTasks:
            if task.end_date < task.start_date:
                raise ValueError("end_date cannot be before start_date")

        def resolve_attached_files(task: TaskProposalInput, task_index: int) -> list[str]:
            resolved = []
            for item in task.attached_files:
                if item.startswith(("http://", "https://", "gs://")):
                    resolved.append(item)
                elif item in chat_media_ref_by_name:
                    resolved.append(chat_media_ref_by_name[item])
            if not resolved and task_index < len(chat_media_refs):
                resolved.append(chat_media_refs[task_index]["file_ref"])
            return resolved

        def build_task(task: TaskProposalInput, idx: int) -> dict:
            desc_parts = [task.description or ""]
            if task.location:
                desc_parts.append(f"Ort: {task.location}")
            if task.trade:
                desc_parts.append(f"Gewerk: {task.trade}")
            return {
                "name": task.name,
                "type": task.task_type,
                "start": task.start_date.isoformat(),
                "end": task.end_date.isoformat(),
                "status": task.priority,
                "description": "\n\n".join(p for p in desc_parts if p),
                "assignedTo": task.assigned_to,
                "progress": 0,
                "dependencies": [],
                "attachedFiles": resolve_attached_files(task, idx),
                "hideChildren": False,
                **({"code": task.code} if task.code else {}),
            }

        payload = {"initialTasks": [build_task(t, i) for i, t in enumerate(initialTasks)], "projectId": resolved_project_id}
        return json.dumps(payload)
    except ValueError as e:
        return json.dumps({"error": str(e)})


# ---------------------------------------------------------------------------
# generate_docx
# ---------------------------------------------------------------------------

def generate_docx(title: str, sections: list[dict[str, str]], filename: str = "document.docx") -> str:
    """Word-Dokument (.docx) erzeugen und als Download bereitstellen.

    Nutze dies wenn der Nutzer einen Bericht, eine Zusammenfassung oder ein Dokument
    als .docx exportieren möchte.

    Args:
        title: Dokumenttitel (Überschrift Ebene 1).
        sections: Liste von Dicts, jeweils mit optionalem "heading" und "body".
        filename: Ausgabedateiname (Standard: document.docx).
    """
    import base64
    import io

    from docx import Document

    doc = Document()
    doc.add_heading(title, 0)
    for section in sections:
        if heading := section.get("heading"):
            doc.add_heading(heading, level=1)
        if body := section.get("body"):
            doc.add_paragraph(body)

    stream = io.BytesIO()
    doc.save(stream)
    stream.seek(0)

    safe_filename = filename if filename.endswith(".docx") else f"{filename}.docx"
    payload = {
        "data": base64.b64encode(stream.read()).decode("utf-8"),
        "filename": safe_filename,
        "mime_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# generate_conversion_ui
# ---------------------------------------------------------------------------

def generate_conversion_ui(project_id: str, conversion_score_percentage: int, parameters_comparison: list[dict]) -> str:
    """Conversion-Dashboard rendern für die Bewertung der Verkaufs-/Gewinnwahrscheinlichkeit.

    Workflow (vor diesem Aufruf):
    1. search_knowledge_base_by_project für das aktuelle Projekt (Vertrag, SIA/OR, Konditionen).
    2. list_my_projects um historische Vergleichsprojekte zu finden.
    3. search_knowledge_base_by_project für die Vergleichsprojekte.
    4. Conversion-Wahrscheinlichkeit in Prozent schätzen.

    parameters_comparison: Liste von Dicts:
    {"property": "Name", "current_project": "Wert", "historic_comparison": "Wert",
     "status": "green|yellow|red", "score": 0-100}
    """
    payload = {
        "project_id": project_id,
        "conversion_score_percentage": conversion_score_percentage,
        "parameters_comparison": parameters_comparison,
    }
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# generate_offer_comparison_ui
# ---------------------------------------------------------------------------

def generate_offer_comparison_ui(project_id: str, offers: list[dict], recommendation: str) -> str:
    """Offerten-Vergleichs-Dashboard rendern (bis zu 4 Anbieter-Offerten nebeneinander).

    Workflow (vor diesem Aufruf):
    1. PDFs der Offerten direkt aus dem Chat analysieren.
    2. Pro/Contra-Argumente und Bewertung pro Offerte extrahieren.
    3. Gesamtscore (0-100) pro Offerte berechnen.

    offers: Liste (max 4) von Dicts:
    {"name": "Anbietername", "overall_score": 0-100, "pros": [...], "cons": [...],
     "parameters": [{"property": "Preis", "value": "CHF 50'000",
                     "status": "green|yellow|red", "score": 0-100}]}
    """
    payload = {
        "project_id": project_id,
        "offers": offers[:4],
        "recommendation": recommendation,
    }
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# generate_hours_journal
# ---------------------------------------------------------------------------

def generate_hours_journal(
    title: str,
    date: str,
    morning_time_start: str,
    morning_time_end: str,
    after_noon_time_start: str,
    after_noon_time_end: str,
    general_information: str = "",
) -> str:
    """Stundenjournal-Formular anzeigen, damit der Benutzer Arbeitszeiten erfassen oder überprüfen kann.

    Gib Datum und Zeiten als ISO-8601-Strings an (z.B. "2026-04-10T07:00:00").

    Args:
        title: Titel des Journals (z.B. "Baustelle Muster AG – Regierapport").
        date: Datum des Eintrags ("2026-04-10T00:00:00").
        morning_time_start: Beginn Morgen ("2026-04-10T07:00:00").
        morning_time_end: Ende Morgen / Mittagspause ("2026-04-10T12:00:00").
        after_noon_time_start: Beginn Nachmittag ("2026-04-10T13:00:00").
        after_noon_time_end: Ende Nachmittag ("2026-04-10T17:30:00").
        general_information: Optionale Bemerkungen.
    """
    payload = {
        "title": title,
        "date": date,
        "morningTimeStart": morning_time_start,
        "morningTimeEnd": morning_time_end,
        "afterNoonTimeStart": after_noon_time_start,
        "afterNoonTimeEnd": after_noon_time_end,
        "generalInformation": general_information,
    }
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# generate_bauprotokoll
# ---------------------------------------------------------------------------

def generate_bauprotokoll(
    project_name: str = "",
    project_address: str = "",
    protocol_number: str = "",
    date: str = "",
    meeting_type: str = "Bausitzung",
    location: str = "",
    protocol_lead_name: str = "",
    participants: list[dict] = [],
    agenda_items: list[dict] = [],
    next_meeting_date: str = "",
    next_meeting_time: str = "",
    next_meeting_location: str = "",
    attachments: list[dict] = [],
) -> str:
    """Bauprotokoll-Formular anzeigen, damit der Benutzer eine Bausitzung protokollieren kann.

    Füllt das Formular vollständig mit den übergebenen Daten vor. Der Benutzer kann alle
    Felder bearbeiten und das Protokoll anschliessend als PDF exportieren oder in der
    Dateiablage speichern.

    Args:
        project_name: Name des Projekts / der Liegenschaft.
        project_address: Adresse des Projekts.
        protocol_number: Protokollnummer (z.B. "3" oder "2026-03").
        date: Datum der Sitzung als ISO-String (z.B. "2026-05-14").
        meeting_type: Art der Sitzung: "Bausitzung" | "Abnahme" | "Mängelprotokoll" | "Planungssitzung" | "Andere".
        location: Sitzungsort (z.B. "Baustellenbüro", "Online").
        protocol_lead_name: Name des Protokollführers / der Protokollführerin.
        participants: Liste von Teilnehmern. Jeder Eintrag: {"name": str, "role": str, "company": str, "presence": "anwesend"|"entschuldigt"|"abwesend"}.
        agenda_items: Liste von Traktanden. Jeder Eintrag: {"title": str, "notes": str, "decision": str, "responsible": str, "dueDate": str (ISO), "status": "offen"|"in_bearbeitung"|"erledigt"}.
        next_meeting_date: Datum der nächsten Sitzung als ISO-String.
        next_meeting_time: Uhrzeit der nächsten Sitzung (z.B. "08:00").
        next_meeting_location: Ort der nächsten Sitzung.
        attachments: Liste von Beilagen. Jeder Eintrag: {"description": str, "reference": str}.
    """
    payload = {
        "projectName": project_name,
        "projectAddress": project_address,
        "protocolNumber": protocol_number,
        "date": date,
        "meetingType": meeting_type,
        "location": location,
        "protocolLeadName": protocol_lead_name,
        "participants": participants,
        "agendaItems": agenda_items,
        "nextMeetingDate": next_meeting_date,
        "nextMeetingTime": next_meeting_time,
        "nextMeetingLocation": next_meeting_location,
        "attachments": attachments,
    }
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# generate_abnahme_protokoll
# ---------------------------------------------------------------------------

def generate_abnahme_protokoll(
    bauobjekt: str = "",
    bauherr_kaeufer: str = "",
    bauleitung: str = "",
    unternehmer: str = "",
    werkvertrag_vom: str = "",
    arbeitsgattung: str = "",
) -> str:
    """Prüfungs- und Abnahme-Protokoll-Formular anzeigen, damit der Benutzer eine Werkabnahme erfassen kann.

    Füllt das Formular mit bekannten Projektdaten vor. Der Benutzer kann alle Felder bearbeiten
    und das Protokoll anschliessend als PDF exportieren.

    Args:
        bauobjekt: Bezeichnung des Bauobjekts / der Liegenschaft.
        bauherr_kaeufer: Name des Bauherrn oder Käufers.
        bauleitung: Name der Bauleitung / des Bauleiters.
        unternehmer: Name des ausführenden Unternehmers.
        werkvertrag_vom: Datum des Werkvertrags als ISO-String (z.B. "2026-04-11").
        arbeitsgattung: Art der Arbeit (z.B. "Sanitär", "Elektro", "Malerarbeiten").
    """
    payload = {
        "bauobjekt": bauobjekt,
        "bauherrKaeufer": bauherr_kaeufer,
        "bauleitung": bauleitung,
        "unternehmer": unternehmer,
        "werkvertragVom": werkvertrag_vom,
        "arbeitsgattung": arbeitsgattung,
    }
    return json.dumps(payload)
