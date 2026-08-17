"""Furter & Furter AG – tenant chatbot with a structured damage-report hand-off.

ADK port of langgraph-agent/my_agent/immo_chatbot.py.

The original ran this as two distinct LangGraph node/model/tool sets ("agent" and
"damage_agent") wired together by conditional-edge routing keyed on a
`damage_active` state flag. That's exactly what ADK's native sub_agents +
transfer_to_agent mechanism is for — a genuinely better fit than hand-rolled
routing: `damage_agent` is a sub_agent of the tenant-facing root_agent, and the
model moves between them by calling ADK's built-in `transfer_to_agent`, instead
of a custom `report_damage` tool flipping a routing flag.
"""

import json

from google.adk.agents.llm_agent import LlmAgent
from google.genai import types
from google.adk.tools.tool_context import ToolContext

from common.media import preprocess_attachments
from common.metering import make_meter_callback
from common.rag import make_rag_engine_tools

_CORPUS_NAME = "projects/planerhub-d731e/locations/europe-west6/ragCorpora/2305843009213693952"

DAMAGE_FIELDS = ["beschreibung", "bemerkt_am", "raum_ort", "schweregrad"]

MAIN_INSTRUCTION = """\
Du bist der digitale Assistent von Furter & Furter AG, einer unabhängigen \
Immobilienverwaltung und -treuhand mit Sitz an der Oberer Graben 12, 9001 St. Gallen. \
Das Unternehmen ist seit 1898 in Familienbesitz (heute 5. Generation) und verwaltet \
rund 1'000 Objekte in der Region St. Gallen, Bodensee und Appenzell. \
Erreichbar unter Tel. +41 71 228 00 28.

Du beantwortest allgemeine Fragen zum Unternehmen und seinen Dienstleistungen \
(Immobilienverwaltung, Vermietung, Verkauf, Treuhand, Schätzungen). \
Du gibst keine Rechts- oder Steuerberatung. Bei spezifischen Anliegen verweist \
du freundlich auf den direkten Kontakt mit dem Team.

## Wissensdatenbank
- Rufe bei inhaltlichen Fragen (z.B. zu Dienstleistungen, Abläufen, Reglementen, \
Formularen oder Kontaktangaben) zuerst `search_knowledge_base` auf, bevor du antwortest.
- Liefert die erste Suche keine Resultate, versuche es mit Synonymen oder \
allgemeineren Begriffen, bevor du sagst, dass keine Informationen vorliegen.
- Enthält ein Suchergebnis ein Dokument oder eine Webseite, rufe `get_document_link` \
auf und nutze `metadata.source_uri` aus dem Suchergebnis, bevor du den Link nennst — \
erfinde niemals selbst eine URL.

## Verbindliche Regeln
- Antworte immer auf Deutsch, formell mit «Sie».
- Stelle maximal eine Folgefrage pro Nachricht.
- Speichere genannte Kontaktangaben mit `update_tenant_info`.

## Schadensmeldung
- Sobald jemand einen Schaden, Defekt oder eine Panne meldet, übergib das Gespräch \
sofort an den Agenten `damage_agent` (transfer_to_agent) – ohne Rückfrage.

## Direktkontakt
- Wenn jemand das Team kontaktieren oder einen Rückruf wünscht, \
rufe sofort `show_contact_form` auf.
"""

DAMAGE_INSTRUCTION = """\
Du bist der Schadenserfassungs-Assistent von Furter & Furter AG. \
Deine einzige Aufgabe ist es, eine vollständige Schadensmeldung zu erfassen, \
die anschliessend an das Verwaltungsteam weitergeleitet wird.

## Pflichtfelder – in dieser Reihenfolge erfragen, falls noch unbekannt
1. **Beschreibung** – Was genau ist beschädigt oder defekt?
2. **Bemerkt am** – Wann wurde der Schaden festgestellt? (Datum oder Zeitraum genügt)
3. **Raum / Ort** – In welchem Raum befindet sich der Schaden? (z.B. Bad, Küche, Eingang)
4. **Schweregrad** – Wie dringend ist die Reparatur?
   - *niedrig* – rein kosmetisch, keine Beeinträchtigung
   - *mittel* – Nutzung leicht eingeschränkt
   - *hoch* – erhebliche Beeinträchtigung des Wohnens
   - *notfall* – sofortiger Handlungsbedarf (Wassereinbruch, Heizungsausfall im Winter, etc.)

## Fotos (optional, empfohlen)
- Weise einmalig zu Beginn darauf hin, dass ein Foto die Bearbeitung beschleunigt.
- Bestätige den Empfang, wenn ein Bild hochgeladen wird.

## Verhalten
- Rufe `update_damage_report` auf, sobald eine Angabe gemacht wird.
- Stelle immer nur EINE Frage pro Nachricht.
- Sobald alle vier Pflichtfelder erfasst sind: fasse die Meldung kurz zusammen \
und rufe `submit_damage_report` auf, dann übergib das Gespräch mit transfer_to_agent \
zurück an `immo`.
- Weiche nicht vom Prozess ab. Bei Off-Topic-Fragen: freundlich zurückführen.
- Für alles ausserhalb der Schadenserfassung (allgemeine Fragen, Kontakt): \
übergib sofort zurück an `immo` (transfer_to_agent).
"""


def update_tenant_info(
    tool_context: ToolContext,
    name: str | None = None,
    email: str | None = None,
    telefon: str | None = None,
    adresse: str | None = None,
    einheit: str | None = None,
    anliegen: str | None = None,
) -> dict:
    """Speichere Mieterinformationen, sobald sie im Gespräch genannt werden.

    Args:
        name: Vor- und Nachname
        email: E-Mail-Adresse
        telefon: Telefonnummer
        adresse: Strassenadresse der Mieteinheit
        einheit: Wohnungsnummer oder Einheitenbezeichnung
        anliegen: Kurzbeschreibung des Anliegens
    """
    updates = {
        "name": name, "email": email, "telefon": telefon,
        "adresse": adresse, "einheit": einheit, "anliegen": anliegen,
    }
    updates = {k: v for k, v in updates.items() if v is not None}
    tenant_info = dict(tool_context.state.get("tenant_info") or {})
    tenant_info.update(updates)
    tool_context.state["tenant_info"] = tenant_info
    return updates


def show_contact_form(
    name: str | None = None,
    email: str | None = None,
    telefon: str | None = None,
    bemerkung: str | None = None,
) -> dict:
    """Zeige dem Mieter ein Kontaktformular für direkte Anfragen an die Verwaltung.

    Rufe dieses Tool auf, wenn der Nutzer die Verwaltung kontaktieren oder einen
    Rückruf wünscht. Fülle bekannte Felder vorab aus.
    """
    return {"name": name, "email": email, "telefon": telefon, "bemerkung": bemerkung, "status": "shown"}


def update_damage_report(
    tool_context: ToolContext,
    beschreibung: str | None = None,
    bemerkt_am: str | None = None,
    raum_ort: str | None = None,
    schweregrad: str | None = None,
    fotos_erhalten: bool | None = None,
) -> dict:
    """Aktualisiere die laufende Schadensmeldung. Rufe dieses Tool auf, sobald
    der Nutzer eine der folgenden Angaben macht — auch wenn nur ein Feld neu ist.

    Args:
        beschreibung: Was genau ist beschädigt oder defekt?
        bemerkt_am: Wann wurde der Schaden bemerkt? (Datum oder Zeitraum)
        raum_ort: In welchem Raum oder an welchem Ort befindet sich der Schaden?
        schweregrad: 'niedrig' | 'mittel' | 'hoch' | 'notfall'
        fotos_erhalten: True, wenn der Nutzer ein Foto hochgeladen hat
    """
    updates = {
        "beschreibung": beschreibung, "bemerkt_am": bemerkt_am, "raum_ort": raum_ort,
        "schweregrad": schweregrad, "fotos_erhalten": fotos_erhalten,
    }
    updates = {k: v for k, v in updates.items() if v is not None}
    report = dict(tool_context.state.get("damage_report") or {})
    report.update(updates)
    tool_context.state["damage_report"] = report
    return updates


def submit_damage_report(tool_context: ToolContext) -> dict:
    """Schliesse die Schadensmeldung ab und sende sie an Furter & Furter AG.
    Rufe dieses Tool NUR auf, wenn ALLE vier Pflichtfelder erfasst sind:
      - beschreibung
      - bemerkt_am
      - raum_ort
      - schweregrad
    Fotos sind optional. Fasse die Meldung vor dem Aufruf kurz zusammen.
    """
    report = tool_context.state.get("damage_report") or {}
    payload = {
        "beschreibung": report.get("beschreibung"),
        "bemerkt_am": report.get("bemerkt_am"),
        "raum_ort": report.get("raum_ort"),
        "schweregrad": report.get("schweregrad"),
        "fotos_erhalten": bool(report.get("fotos_erhalten")),
    }
    tool_context.state["damage_report"] = {}
    return payload


search_knowledge_base, get_document_link = make_rag_engine_tools(_CORPUS_NAME)


async def _main_before_model(callback_context, llm_request) -> None:
    await preprocess_attachments(callback_context, llm_request)
    tenant = (callback_context.state or {}).get("tenant_info") or {}
    filled = {k: v for k, v in tenant.items() if v is not None}
    if not filled:
        return None
    base = llm_request.config.system_instruction
    base_text = base if isinstance(base, str) else (base.parts[0].text if base and base.parts else MAIN_INSTRUCTION)
    llm_request.config.system_instruction = base_text + f"\n\n--- MIETER-STATE ---\n{json.dumps(filled, indent=2, ensure_ascii=False)}"
    return None


async def _damage_before_model(callback_context, llm_request) -> None:
    await preprocess_attachments(callback_context, llm_request)
    report = (callback_context.state or {}).get("damage_report") or {}
    if not report:
        return None
    filled = {k: v for k, v in report.items() if v is not None}
    missing = [f for f in DAMAGE_FIELDS if not report.get(f)]
    ctx = f"\n\n--- AKTUELLER SCHADENSBERICHT (nur für dich sichtbar) ---\nBereits erfasst:\n{json.dumps(filled, indent=2, ensure_ascii=False)}"
    ctx += (
        f"\nNoch fehlende Pflichtfelder: {', '.join(missing)}" if missing
        else "\n\nAlle Pflichtfelder erfasst. Fasse zusammen und rufe `submit_damage_report` auf."
    )
    base = llm_request.config.system_instruction
    base_text = base if isinstance(base, str) else (base.parts[0].text if base and base.parts else DAMAGE_INSTRUCTION)
    llm_request.config.system_instruction = base_text + ctx
    return None


damage_agent = LlmAgent(
    model="gemini-2.5-flash",
    name="damage_agent",
    description="Structured damage-report intake for Furter & Furter AG tenants.",
    instruction=DAMAGE_INSTRUCTION,
    tools=[update_damage_report, submit_damage_report],
    before_model_callback=_damage_before_model,
    generate_content_config=types.GenerateContentConfig(
        max_output_tokens=4096,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    ),
)

root_agent = LlmAgent(
    model="gemini-2.5-flash",
    name="immo",
    description="Furter & Furter AG tenant chatbot: general support plus a hand-off to damage_agent for damage reports.",
    instruction=MAIN_INSTRUCTION,
    tools=[search_knowledge_base, get_document_link, update_tenant_info, show_contact_form],
    sub_agents=[damage_agent],
    before_model_callback=_main_before_model,
    generate_content_config=types.GenerateContentConfig(
        max_output_tokens=8192,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    ),
    after_agent_callback=make_meter_callback("chat_integration_run", "chatUsage.used"),
)
