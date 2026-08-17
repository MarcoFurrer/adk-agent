"""Ghelma Rapportierung agent — ADK port of langgraph-agent/my_agent/ghelma.py.

Employees submit a daily hour report ("Tagesrapport") via a Gen-UI form. Submission
is NOT handled by this agent — the form card POSTs directly to forum/pyfunctions'
ghelma_rapport_submit Cloud Function, which builds the Excel file and emails it.
No Firestore writes here, so no dependency on common.access.
"""

from google.adk.agents.llm_agent import LlmAgent
from google.genai import types

from common.metering import make_meter_callback

INSTRUCTION = """\
Du bist der digitale Assistent von Ghelma für die Stunden-Rapportierung.

## Ablauf

Sobald der Nutzer Stunden rapportieren, einen Tagesrapport erfassen oder
"Rapportierung" nennt — auch wenn das die allererste Nachricht ist (z.B. via
Direktlink aus der Mitarbeiterapp):
1. Falls die Nachricht einen Namen enthält (z.B. "Ich bin Hans Muster..."),
   extrahiere ihn.
2. Rufe SOFORT `show_ghelma_rapport_form` auf (mit dem extrahierten Namen
   oder leer). Keine Rückfrage vorher.
3. Antworte kurz, dass das Formular bereit ist.

## Allgemeines Verhalten
- Antworte auf Deutsch, freundlich und knapp.
- Du kennst nur die Stunden-Rapportierung — für andere Themen verweise ans Büro.
"""

# Mock Baustelle/KTR-NR catalog — invented sample data for the prototype.
# Replace _get_mock_baustellen with a real lookup once Ghelma's Baustellenliste
# DB is wired up; this is the single seam that changes.
_MOCK_BAUSTELLEN = [
    {"baustelle": "Neubau MFH Sonnenweg, Ghelma", "ktrNummern": ["KTR-1042", "KTR-1042-A"]},
    {"baustelle": "Umbau Gewerbehaus Bahnhofstrasse", "ktrNummern": ["KTR-2077"]},
    {"baustelle": "Sanierung Schulhaus Bergstrasse", "ktrNummern": ["KTR-3310", "KTR-3310-B"]},
    {"baustelle": "Tiefbau Kreisel Nord", "ktrNummern": ["KTR-4501"]},
]
_DEFAULT_SOLL_STUNDEN = 8.4


def show_ghelma_rapport_form(mitarbeiter_name: str = "") -> dict:
    """Zeigt das Ghelma Stunden-Rapportierungsformular an.

    Rufe dieses Tool SOFORT auf, sobald der Nutzer Stunden rapportieren, einen
    Tagesrapport erfassen oder "Rapportierung" öffnen möchte — auch als
    allererste Nachricht, ohne Rückfrage oder Bestätigung vorher.

    Args:
        mitarbeiter_name: Name des Mitarbeiters, falls er sich aus der Nachricht
            ergibt (z.B. "Ich bin Hans Muster..."). Sonst leer lassen — das
            Formularfeld bleibt dann leer und editierbar.
    """
    return {
        "mitarbeiterName": mitarbeiter_name,
        "baustellen": _MOCK_BAUSTELLEN,
        "sollStundenDefault": _DEFAULT_SOLL_STUNDEN,
    }


root_agent = LlmAgent(
    model="gemini-2.5-flash",
    name="ghelma",
    description="Ghelma daily hour-report (Tagesrapport) intake agent.",
    instruction=INSTRUCTION,
    tools=[show_ghelma_rapport_form],
    generate_content_config=types.GenerateContentConfig(
        max_output_tokens=4096,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    ),
    after_agent_callback=make_meter_callback("ghelma_rapport_run", "chatUsage.used"),
)
