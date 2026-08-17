import asyncio
import base64
import json
import logging
import os
from typing import Literal, Optional

from google.adk.tools.tool_context import ToolContext
from langchain_google_genai import ChatGoogleGenerativeAI
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from pydantic import BaseModel

from my_agent.tools.materialofferten import PriceRequest, SupplierOffer
from common.env import FIREBASE_PROJECT_ID, VERTEX_LOCATION
from common.history import all_user_media

log = logging.getLogger("agent.materialofferten")

_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    max_output_tokens=16384,
    max_retries=3,
    vertexai=True,
    project=FIREBASE_PROJECT_ID,
    location=VERTEX_LOCATION,
    thinking_budget=0,
)

AnalysisMode = Literal["price_comparison", "completeness", "contract_reconciliation"]

# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------

_REFERENCE_SYSTEM = """\
Du bist ein Experte für Schweizer Bauwesen und Materialofferten.

Extrahiere alle Positionen aus der Preisanfrage oder dem Werkvertrag.
Normalisiere Beschreibungen so, dass verschiedene Lieferantenbezeichnungen
später eindeutig zugeordnet werden können.

Regeln:
- description: Kurze, normalisierte Beschreibung (z.B. "Gipskarton GKB 12.5mm Wand")
- material: Hauptmaterial (z.B. "Gipskarton", "Dämmung", "Estrich")
- specification: Technische Spezifikation (z.B. "NSi/Sicht", "GKB 12.5mm", "MW 80mm")
- quantity: Menge als Zahl
- unit: Einheit (m², m³, lfm, Stk, t, kg)
- quality_requirements: Qualitätsvorgaben als Text (optional)

Antworte ausschliesslich mit dem JSON-Objekt.
"""

_ref_model = _llm.with_structured_output(PriceRequest)


class _OfferList(BaseModel):
    offers: list[SupplierOffer]


_OFFER_SYSTEM = """\
Du bist ein Experte für Schweizer Bauwesen und Materialofferten.

Extrahiere alle Lieferantenangebote aus den folgenden Dokumenten und ordne
jede Position der entsprechenden Referenzposition zu.

Referenzpositionen (Preisanfrage):
{reference}

Regeln:
- supplier_name: Firmenname des Lieferanten (aus Briefkopf/Header)
- matched_to: Exakte description aus den Referenzpositionen oben (semantische Zuordnung)
- supplier_description: Originalbezeichnung des Lieferanten
- unit_price: Einheitspreis in CHF (ohne Transport)
- total_price: Gesamtpreis = quantity × unit_price
- quantity_matches: false wenn Menge abweicht
- quality_matches: false wenn Qualität/Spezifikation abweicht
- deviation_note: Kurze Beschreibung der Abweichung (Menge, Qualität, etc.)
- transport_cost: Transportkosten in CHF (0 wenn inkl. oder nicht angegeben)
- missing_positions: Liste der descriptions aus Referenz, die nicht angeboten wurden
- payment_conditions: Zahlungskonditionen als Text
- delivery_time: Lieferzeit als Text

Antworte ausschliesslich mit dem JSON-Objekt.
"""

_offer_model = _llm.with_structured_output(_OfferList)


def _to_media_block(part) -> dict:
    return {
        "type": "media",
        "mime_type": part.mime_type,
        "data": base64.b64encode(part.data).decode("utf-8"),
    }


async def _extract_reference(pdfs: list) -> Optional[PriceRequest]:
    if not pdfs:
        return None
    try:
        result: PriceRequest = await _ref_model.ainvoke([
            {"role": "system", "content": _REFERENCE_SYSTEM},
            {"role": "user", "content": [_to_media_block(pdfs[0])]},
        ])
        log.debug("[materialofferten] reference: %d items", len(result.items))
        return result
    except Exception as e:
        log.error("[materialofferten] reference extraction failed: %s", e)
        return None


def _reference_json(ref: PriceRequest) -> str:
    return json.dumps(
        [{"description": i.description, "specification": i.specification,
          "quantity": i.quantity, "unit": i.unit}
         for i in ref.items],
        ensure_ascii=False, indent=2,
    )


async def _extract_single_offer(pdf, system: str) -> Optional[SupplierOffer]:
    try:
        result: _OfferList = await _offer_model.ainvoke([
            {"role": "system", "content": system},
            {"role": "user", "content": [_to_media_block(pdf)]},
        ])
        return result.offers[0] if result.offers else None
    except Exception as e:
        log.error("[materialofferten] single offer extraction failed: %s", e)
        return None


async def _extract_offers(pdfs: list, ref: PriceRequest) -> list[SupplierOffer]:
    offer_pdfs = pdfs[1:]  # skip first (reference)
    if not offer_pdfs:
        return []
    system = _OFFER_SYSTEM.format(reference=_reference_json(ref))
    results = await asyncio.gather(*[_extract_single_offer(pdf, system) for pdf in offer_pdfs])
    offers = [o for o in results if o is not None]
    log.debug("[materialofferten] extracted %d offers from %d PDFs", len(offers), len(offer_pdfs))
    return offers


# ---------------------------------------------------------------------------
# Payload builder
# ---------------------------------------------------------------------------

def _build_payload(mode: AnalysisMode, ref: PriceRequest, offers: list[SupplierOffer]) -> dict:
    rows = []
    for item in ref.items:
        cells = []
        prices = []
        for offer in offers:
            match = next((i for i in offer.items if i.matched_to == item.description), None)
            if match:
                prices.append(match.unit_price)
                cells.append({
                    "supplier": offer.supplier_name,
                    "unit_price": match.unit_price,
                    "total_price": match.total_price,
                    "supplier_description": match.supplier_description,
                    "quantity_matches": match.quantity_matches,
                    "quality_matches": match.quality_matches,
                    "deviation_note": match.deviation_note,
                    "missing": False,
                })
            else:
                cells.append({
                    "supplier": offer.supplier_name,
                    "missing": True,
                    "unit_price": None,
                    "total_price": None,
                    "supplier_description": None,
                    "quantity_matches": True,
                    "quality_matches": True,
                    "deviation_note": None,
                })

        if prices:
            min_price = min(prices)
            for cell in cells:
                cell["is_cheapest"] = not cell["missing"] and cell["unit_price"] == min_price
        else:
            for cell in cells:
                cell["is_cheapest"] = False

        best = min(
            (c for c in cells if not c["missing"]),
            key=lambda c: c["unit_price"],
            default=None,
        )

        rows.append({
            "description": item.description,
            "material": item.material,
            "specification": item.specification,
            "quantity": item.quantity,
            "unit": item.unit,
            "quality_requirements": item.quality_requirements,
            "cells": cells,
            "best_supplier": best["supplier"] if best else None,
            "best_unit_price": best["unit_price"] if best else None,
        })

    transport_cells = [{"supplier": o.supplier_name, "cost": o.transport_cost} for o in offers]
    totals = {o.supplier_name: o.total_price for o in offers}
    best_overall = min(totals, key=totals.get) if totals else None

    return {
        "mode": mode,
        "title": ref.title,
        "supplier_names": [o.supplier_name for o in offers],
        "rows": rows,
        "transport_cells": transport_cells,
        "summary": {"best_overall": best_overall, "totals": totals},
    }


# ---------------------------------------------------------------------------
# Excel generation
# ---------------------------------------------------------------------------

_HDR_FILL  = PatternFill("solid", fgColor="4472C4")
_HDR_FONT  = Font(bold=True, color="FFFFFF")
_BEST_FILL = PatternFill("solid", fgColor="E2EFDA")
_MISS_FILL = PatternFill("solid", fgColor="FCE4D6")
_WARN_FILL = PatternFill("solid", fgColor="FFEB9C")


def _generate_excel(ref: PriceRequest, offers: list[SupplierOffer], payload: dict) -> tuple[str, str]:
    import io

    wb = Workbook()

    ws = wb.active
    ws.title = "Preisvergleich"

    suppliers = [o.supplier_name for o in offers]
    header = ["Pos.", "Beschreibung", "Spezifikation", "Menge", "Einheit"]
    for s in suppliers:
        header += [f"EP {s} (CHF)", f"GP {s} (CHF)", f"Abw. {s}"]
    header.append("Günstigster")

    for col, h in enumerate(header, 1):
        c = ws.cell(row=1, column=col, value=h)
        c.fill = _HDR_FILL
        c.font = _HDR_FONT
        c.alignment = Alignment(horizontal="center", wrap_text=True)

    last_data_row = 1
    for row_i, row in enumerate(payload["rows"], 2):
        last_data_row = row_i
        ws.cell(row=row_i, column=1, value=row.get("material") or "–")
        ws.cell(row=row_i, column=2, value=row["description"])
        ws.cell(row=row_i, column=3, value=row.get("specification") or "–")
        ws.cell(row=row_i, column=4, value=row["quantity"])
        ws.cell(row=row_i, column=5, value=row["unit"])
        for off_i, cell in enumerate(row["cells"]):
            col = 6 + off_i * 3
            if cell["missing"]:
                for c in range(col, col + 3):
                    xc = ws.cell(row=row_i, column=c, value="–" if c == col else None)
                    xc.fill = _MISS_FILL
            else:
                ep = ws.cell(row=row_i, column=col, value=cell["unit_price"])
                gp = ws.cell(row=row_i, column=col + 1, value=cell["total_price"])
                ws.cell(row=row_i, column=col + 2, value=cell.get("deviation_note") or "")
                if cell.get("is_cheapest"):
                    ep.fill = _BEST_FILL
                    gp.fill = _BEST_FILL
                elif not cell["quality_matches"] or not cell["quantity_matches"]:
                    ep.fill = _WARN_FILL
                    gp.fill = _WARN_FILL
        ws.cell(row=row_i, column=6 + len(offers) * 3, value=row.get("best_supplier") or "–")

    transport_row = last_data_row + 2
    ws.cell(row=transport_row, column=2, value="Transportkosten").font = Font(bold=True)
    for off_i, tc in enumerate(payload["transport_cells"]):
        ws.cell(row=transport_row, column=6 + off_i * 3, value=tc["cost"] or "inkl.")

    total_row = transport_row + 1
    ws.cell(row=total_row, column=2, value="Gesamttotal (inkl. Transport)").font = Font(bold=True)
    for off_i, offer in enumerate(offers):
        ws.cell(row=total_row, column=6 + off_i * 3, value=offer.total_price).font = Font(bold=True)

    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 40)
    ws.row_dimensions[1].height = 36

    ws2 = wb.create_sheet("Vollständigkeit")
    hdr2 = ["Beschreibung"] + suppliers
    for col, h in enumerate(hdr2, 1):
        c = ws2.cell(row=1, column=col, value=h)
        c.fill = _HDR_FILL
        c.font = _HDR_FONT
    for row_i, row in enumerate(payload["rows"], 2):
        ws2.cell(row=row_i, column=1, value=row["description"])
        for off_i, cell in enumerate(row["cells"]):
            c = ws2.cell(row=row_i, column=off_i + 2, value="✗ Fehlt" if cell["missing"] else "✓")
            c.fill = _MISS_FILL if cell["missing"] else _BEST_FILL

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    title = (ref.title or "Materialofferten").replace(" ", "_")
    return base64.b64encode(buf.getvalue()).decode(), f"{title}_Vergleich.xlsx"


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

async def compare_materialofferten(
    mode: AnalysisMode = "price_comparison",
    supplier_names: Optional[list[str]] = None,
    tool_context: ToolContext = None,
) -> str:
    """Vergleich von Materialofferten verschiedener Lieferanten.

    Aufrufen wenn der Nutzer Offerten von Lieferanten vergleichen möchte:
    - Preisvergleich über alle Positionen → mode='price_comparison'
    - Vollständigkeitsprüfung (wurden alle Positionen angeboten?) → mode='completeness'
    - Abgleich mit Werkvertrag → mode='contract_reconciliation'

    Voraussetzung: Mindestens 2 PDFs hochgeladen:
    - 1. PDF: Preisanfrage / Werkvertrag (Referenz)
    - Weitere PDFs: je eine Offerte pro Lieferant

    Die Positionen werden semantisch abgeglichen — verschiedene Bezeichnungen
    beim gleichen Material werden automatisch erkannt und zugeordnet.

    Args:
        mode: Art des Vergleichs
        supplier_names: Bekannte Firmennamen der Lieferanten (optional)
    """
    pdfs = all_user_media(tool_context, mime_prefix="application/pdf")

    ref = await _extract_reference(pdfs)
    if not ref:
        return "Keine Preisanfrage/Werkvertrag-PDF gefunden. Bitte lade zuerst die Preisanfrage als PDF hoch."

    offers = await _extract_offers(pdfs, ref)
    if not offers:
        return (
            f"Referenz erkannt: **{ref.title or 'Preisanfrage'}** mit {len(ref.items)} Positionen.\n\n"
            "Keine Lieferantenangebote gefunden. Bitte lade die Offerten-PDFs (eine pro Lieferant) hoch."
        )

    payload = _build_payload(mode, ref, offers)
    excel_data, excel_filename = _generate_excel(ref, offers, payload)
    payload["excel_data"] = excel_data
    payload["excel_filename"] = excel_filename

    best = payload["summary"]["best_overall"]
    total = payload["summary"]["totals"].get(best, 0)
    summary = (
        f"{ref.title or 'Preisanfrage'} · {len(ref.items)} Pos. · "
        f"{len(offers)} Lieferanten · Günstigster: {best} (CHF {total:,.2f})"
        if best else
        f"{ref.title or 'Preisanfrage'} · {len(ref.items)} Pos. · {len(offers)} Lieferanten"
    )
    payload["summary_text"] = summary
    log.debug("[materialofferten] done: mode=%s items=%d offers=%d", mode, len(ref.items), len(offers))

    return json.dumps(payload)
