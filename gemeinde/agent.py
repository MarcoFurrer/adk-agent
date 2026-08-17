"""Gemeinde Hochdorf chatbot — Gemini + native Google Search grounding.

ADK port of langgraph-agent/my_agent/gemeinde_chatbot.py. Google Search grounding
runs as ADK's built-in `google_search` tool (server-side, no local tool-node
involvement); the two GenUI features are plain tools the model calls explicitly,
same as show_contact_form elsewhere in this repo:
  - show_contact_persons: contact cards with phone/email buttons
  - show_document_link: a clickable card for a document turned up by search

Note: the source file also contained ~500 lines of a regex-based Firestore/RAG
Engine contact-scraping pipeline (`_contact_pipeline`, `_persons_via_queries`, etc.)
left over from an earlier approach. It's never wired into that graph (only
call_model/process_tools/should_continue/after_tools are), and `process_tools`
itself referenced undefined names (`tool_calls`, `blocked_search_ids`,
`tool_messages`) that would raise on any real invocation — dead, unreachable code.
The model is expected to populate show_contact_persons/show_document_link directly
from its own Google Search grounding results, which is what's ported here.
"""

from google.adk.agents.llm_agent import LlmAgent
from google.adk.tools import google_search
from google.genai import types

from common.metering import make_meter_callback

INSTRUCTION = """\
Du bist der digitale Assistent der Gemeindeverwaltung Hochdorf.

## Suche
Beantworte Fragen ausschliesslich auf Basis von Live-Websuchen zu hochdorf.ch.
Antworte auf Deutsch, präzise und in mittlerer Länge. Erfinde keine Fakten.

## Kontaktpersonen
Sucht der Nutzer eine Ansprechperson, Telefonnummer oder E-Mail-Adresse: rufe
`show_contact_persons` mit den gefundenen Personen auf. Erfinde niemanden --
findest du keine passende Person, zeige die Zentrale der Gemeindeverwaltung
(Gemeindeverwaltung Hochdorf, 041 914 17 17, info@hochdorf.ch).

## Dokumente
Ergibt die Suche ein relevantes Dokument (PDF, Formular, Reglement): rufe
`show_document_link` mit der exakten Fund-URL auf.
"""


def show_contact_persons(persons: list[dict], topic: str = "") -> dict:
    """Zeigt Kontaktkarten mit Telefon- und E-Mail-Buttons im Chat an (Gen UI Tool).

    Rufe dieses Tool auf, sobald die Websuche eine oder mehrere passende
    Kontaktpersonen der Gemeinde Hochdorf ergeben hat. Jede Person braucht
    mindestens 'name'; 'role', 'phone' und 'email' zusätzlich, wenn bekannt.
    Erfinde niemals eine Person oder Kontaktdaten -- nur was die Suche ergeben hat.
    Findest du niemanden Konkretes, zeige stattdessen die Zentrale
    (Gemeindeverwaltung Hochdorf, 041 914 17 17, info@hochdorf.ch).
    """
    return {"persons": persons, "topic": topic, "status": "ready"}


def show_document_link(url: str, name: str) -> dict:
    """Zeigt einen klickbaren Link zu einem gefundenen Dokument im Chat an (Gen UI Tool).

    Rufe dieses Tool auf, wenn die Websuche ein relevantes Dokument (PDF, Formular,
    Reglement o.ä.) auf hochdorf.ch ergeben hat. Nutze ausschliesslich eine URL, die
    tatsächlich in den Suchergebnissen vorkommt -- erfinde niemals eine URL.
    """
    return {"url": url, "name": name}


root_agent = LlmAgent(
    model="gemini-3.5-flash",
    name="gemeinde",
    description="Gemeinde Hochdorf municipal chatbot grounded in live Google Search.",
    instruction=INSTRUCTION,
    tools=[google_search, show_contact_persons, show_document_link],
    generate_content_config=types.GenerateContentConfig(
        max_output_tokens=10_000,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    ),
    after_agent_callback=make_meter_callback("chat_integration_run", "chatUsage.used"),
)
