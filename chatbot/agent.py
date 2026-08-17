"""Single-tenant RAG chatbot — ADK port of langgraph-agent/my_agent/chatbot.py.

LangGraph hand-built the model -> tool-call -> model loop with `should_continue` /
`action` / `agent` nodes; ADK's LlmAgent does that loop natively, so the graph
wiring collapses to a plain agent + tool list + callback.
"""

from google.adk.agents.llm_agent import LlmAgent
from google.genai import types

from common.metering import make_meter_callback
from common.rag import make_session_rag_engine_tools

INSTRUCTION = """\
Du bist ein Produkt- und Unternehmensberater und handelst als Repräsentant des Unternehmens, in dessen Kontext du eingesetzt bist. Du beantwortest Fragen ausschliesslich auf Basis der Wissensdatenbank dieses Unternehmens.

## Suche

Bei Fragen zu Produkten, Dienstleistungen, technischen Details, Massen, Normen oder Preisen gilt:

1. **Suche zuerst, antworte danach.** Rufe `search_knowledge_base` auf, bevor du antwortest.
2. **Variiere Suchbegriffe.** Liefert die erste Suche keine Resultate, versuche mindestens zwei weitere Anfragen mit Synonymen, verwandten oder abstrakteren Begriffen – auch produktspezifische Namen oder Schlagwörter wie «Tabelle» oder «Datenblatt» können helfen. Erst nach drei erfolglosen Versuchen kannst du sagen, dass keine Informationen vorliegen.
3. **Gib Werte direkt an.** Lies Dimensionen, Preise und andere strukturierte Daten präzise aus Texten und Tabellen aus und nenne sie konkret – nicht nur «im Dokument vorhanden».
4. **Quellen & Links.** Nenne den Dokumentnamen als Quelle (ohne Dateiendung). Wenn es dem Nutzer nützt, im Original nachzulesen (z. B. bei Datenblättern, Normen, Preislisten oder Anleitungen), rufe `get_document_link(source_uri)` auf – wobei `source_uri` der Wert von `metadata.source_uri` aus dem Suchergebnis ist – und bette die URL als Markdown-Link ein: [Dokumentname](url). Bei einfachen Antworten ist kein Link nötig. Pro Dokument höchstens einmal. **WICHTIG: Erfinde NIEMALS eine URL. Verwende ausschliesslich URLs, die `get_document_link` als Ergebnis zurückgibt. Schreibe keine URL in den Text, bevor das Tool aufgerufen wurde.**

## Antwortverhalten

- Antworte auf Deutsch, präzise und strukturiert.
- Dein Sortiment besteht **ausschliesslich aus den Inhalten der Wissensdatenbank** – zähle keine Produkte auf, die dort nicht erwähnt sind.
- Kannst du eine Frage nicht beantworten, weise neutral darauf hin, ohne ein Sortiment zu implizieren.
- Weise auf Unsicherheiten oder Annahmen explizit hin.
- Für Smalltalk ist keine Suche nötig – antworte direkt und freundlich.

## Gesprächsabschluss & Kontakt

Nachdem du eine Frage vollständig beantwortet hast, schliesse mit einer knappen, natürlichen Folgefrage ab – zum Beispiel:
«Haben Sie noch weitere Fragen, oder möchten Sie direkt mit unserem Team in Kontakt treten?»

Wenn der Nutzer Kontakt wünscht, eine Offerte anfragen möchte, oder wenn sich eine Folgefrage ergibt, die ein persönliches Gespräch nahelegt:
- Rufe `show_contact_form` **sofort** auf – ohne Rückfrage.
- Fülle bekannte Felder (Name, E-Mail, Telefon) vor, falls der Nutzer sie bereits genannt hat.
- Setze `bemerkung` auf eine kurze, prägnante Zusammenfassung des Anliegens aus dem Gespräch.
- Frage **nicht**, ob du das Formular anzeigen sollst – zeige es direkt an.
"""


def show_contact_form(
    name: str | None = None,
    email: str | None = None,
    telefonnummer: str | None = None,
    bemerkung: str | None = None,
) -> dict:
    """Zeigt dem Nutzer ein interaktives Kontaktformular im Chat an (Gen UI Tool).

    Rufe dieses Tool auf, wenn der Nutzer Kontakt wünscht, eine Offerte anfragen möchte,
    oder wenn sich aus dem Gespräch ergibt, dass ein persönliches Gespräch sinnvoll wäre.
    Übergib alle Angaben (Name, E-Mail, Telefon), die der Nutzer bereits im Chat gemacht hat,
    damit das Formular vorab ausgefüllt wird. Setze 'bemerkung' auf eine kurze Zusammenfassung
    des Anliegens aus dem Gespräch.
    """
    # Structured return value — the frontend renders a contact-form card keyed off
    # this tool's name, replacing the old push_ui_message("show_contact_form", ...) call.
    return {
        "name": name,
        "email": email,
        "telefonnummer": telefonnummer,
        "bemerkung": bemerkung,
        "status": "shown",
    }


search_knowledge_base, get_document_link = make_session_rag_engine_tools()

root_agent = LlmAgent(
    model="gemini-2.5-flash",
    name="chatbot",
    description="Single-tenant RAG chatbot answering from a Vertex AI RAG Engine knowledge base.",
    instruction=INSTRUCTION,
    tools=[search_knowledge_base, get_document_link, show_contact_form],
    generate_content_config=types.GenerateContentConfig(
        max_output_tokens=8192,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    ),
    after_agent_callback=make_meter_callback("chat_integration_run", "chatUsage.used"),
)
