import base64
import io
import json
import logging
import tempfile

from concrete_sdk.werkvertrag.grobkategorie import GROBKATEGORIE_ALIASES, classify_positions
from concrete_sdk.werkvertrag.parser import Position, WerkvertragParser, join_pages
from concrete_sdk.werkvertrag.transcribe import PDFTranscriber
from google.adk.tools.tool_context import ToolContext
from langchain_google_genai import ChatGoogleGenerativeAI
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from common.env import FIREBASE_PROJECT_ID
from common.history import latest_user_media

log = logging.getLogger("agent.werkvertrag_excel")

_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    max_output_tokens=65536,
    max_retries=3,
    vertexai=True,
    project=FIREBASE_PROJECT_ID,
    location="eu",
)

# ---------------------------------------------------------------------------
# Excel generation
# ---------------------------------------------------------------------------

_HDR_FILL = PatternFill("solid", fgColor="4472C4")
_HDR_FONT = Font(bold=True, color="FFFFFF")
_SECTION_FILL = PatternFill("solid", fgColor="D9E1F2")
_SECTION_FONT = Font(bold=True)

_COLUMNS = ["Position", "Bezeichnung", "Menge", "Einheit", "Seiten"]


def _menge_str(menge) -> str:
    if isinstance(menge, float):
        return f"{menge:g}"
    return str(menge) if menge is not None else ""


def _own_text_one_line(text: str) -> str:
    # Only the leaf's own final "\n\n"-segment (see grobkategorie._own_text) -- the inherited
    # group/subgroup header text isn't worth repeating on every single row of its category.
    own = text.rsplit("\n\n", 1)[-1].strip()
    return " ".join(own.split())


def _generate_excel(by_kategorie: dict[str, list[Position]], title: str) -> tuple[str, str]:
    wb = Workbook()
    ws = wb.active
    ws.title = "Grobkategorien"

    row = 1
    for kategorie, positions in by_kategorie.items():
        seiten = sorted({pg for p in positions for pg in p.pages})
        header_cell = ws.cell(row=row, column=1, value=f"{kategorie} ({len(positions)} Positionen)")
        header_cell.font = _SECTION_FONT
        for col in range(1, len(_COLUMNS) + 1):
            ws.cell(row=row, column=col).fill = _SECTION_FILL
        if seiten:
            ws.cell(row=row, column=len(_COLUMNS), value=f"Seiten: {', '.join(str(s) for s in seiten)}")
        row += 1

        for col, label in enumerate(_COLUMNS, 1):
            c = ws.cell(row=row, column=col, value=label)
            c.fill = _HDR_FILL
            c.font = _HDR_FONT
            c.alignment = Alignment(horizontal="center")
        row += 1

        for p in positions:
            ws.cell(row=row, column=1, value=p.number)
            ws.cell(row=row, column=2, value=_own_text_one_line(p.text))
            ws.cell(row=row, column=3, value=_menge_str(p.menge))
            ws.cell(row=row, column=4, value=p.einheit or "")
            ws.cell(row=row, column=5, value=", ".join(str(pg) for pg in p.pages))
            row += 1

        row += 1  # blank separator row between categories

    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 60)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    safe_title = (title or "Werkvertrag").replace(" ", "_")
    return base64.b64encode(buf.getvalue()).decode(), f"{safe_title}_Grobkategorien.xlsx"


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


async def parse_werkvertrag_grobkategorie(tool_context: ToolContext) -> str:
    """Parst einen hochgeladenen Werkvertrag (Leistungsverzeichnis) und erstellt eine Excel-Datei
    mit allen Positionen, gruppiert nach Grobkategorie (Leimholz, Daemmung, Baumaterial, ...).

    Aufrufen wenn der Nutzer einen Werkvertrag hochlädt und eine Übersicht/Auswertung nach
    Materialkategorien möchte.

    Voraussetzung: Mindestens ein PDF (Werkvertrag/Leistungsverzeichnis) im Chat hochgeladen.
    """
    pdf = latest_user_media(tool_context, mime_prefix="application/pdf")
    if not pdf:
        return "Kein PDF im Chat gefunden. Bitte lade den Werkvertrag als PDF hoch und versuche es erneut."

    try:
        log.info("[werkvertrag_excel] transcribing werkvertrag PDF via Gemini ...")
        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(pdf.data)
            tmp.flush()
            transcriber = PDFTranscriber(tmp.name, _llm)
            await transcriber.transcribe()
        log.info("[werkvertrag_excel] transcription done: %d pages", len(transcriber.page_transcriptions))

        tagged_text = join_pages(transcriber.page_transcriptions)
        werkvertrag = WerkvertragParser(tagged_text).parse()
        log.info("[werkvertrag_excel] werkvertrag parsed: %d Positionen", len(werkvertrag.positionen))

        priced_leaves = [
            p for p in werkvertrag.positionen
            if p.level == "leaf" and p.menge is not None and p.einheit is not None
        ]
        classify_positions(priced_leaves)
    except Exception as e:
        log.exception("[werkvertrag_excel] extraction failed")
        return f"Extraktion fehlgeschlagen ({type(e).__name__}: {e}). Bitte versuche es erneut."

    by_kategorie: dict[str, list[Position]] = {kategorie: [] for kategorie in GROBKATEGORIE_ALIASES}
    for p in priced_leaves:
        for kategorie in p.grobkategorie:
            by_kategorie[kategorie].append(p)
    by_kategorie = {k: v for k, v in by_kategorie.items() if v}

    title = werkvertrag.kopf.projekt_bezeichnung or werkvertrag.kopf.objekt or "Werkvertrag"
    excel_data, excel_filename = _generate_excel(by_kategorie, title)

    n_categories = len(by_kategorie)
    summary = f"{title} · {len(priced_leaves)} Positionen · {n_categories} Grobkategorien erkannt"

    payload = {
        "summary": summary,
        "title": title,
        "n_positions": len(priced_leaves),
        "n_categories": n_categories,
        "excel_data": excel_data,
        "excel_filename": excel_filename,
    }
    log.info("[werkvertrag_excel] done: positions=%d categories=%d", len(priced_leaves), n_categories)

    return json.dumps(payload)
