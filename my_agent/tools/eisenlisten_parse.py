"""Reine PDF-/CSV-Logik für Eisenlisten (ohne Firebase/LangGraph)."""

from __future__ import annotations

import csv
import io
import re
from typing import Any

CSV_FIELDNAMES = [
    "Datei-ID",
    "Dateiname",
    "Typ",
    "Stück",
    "Höhe (cm)",
    "Gesamtlänge (m)",
    "Fuss",
    "Gesamttotal (kg)",
    "Aktualisiert am",
    "Hinweis",
]
_CSV_LEGACY_HEADERS = {
    "file_id": "Datei-ID",
    "file_name": "Dateiname",
    "gesamttotal_kg": "Gesamttotal (kg)",
    "updated_at": "Aktualisiert am",
    "notes": "Hinweis",
}
TYP_DISTANZKORB = "Distanzkorb"
TYP_STELLBUEGEL = "Stellbügel"
_BEP_ROW_RE = re.compile(
    r"^(\d+)\s+(\d+)\s+([\d\s.'’]+?)\s+(mit|ohne)\s*$",
    re.IGNORECASE,
)
_DK_START = re.compile(r"Distanzkörbe\s*\(DK\)", re.IGNORECASE)
_STB_BLOCK_START = re.compile(r"(?:^|\n)\s*Stellbügel\s*\(StB\)\s*(?:\n|$)", re.IGNORECASE)
_BEP_SECTION_END = re.compile(r"(?:^|\n)(?:STAHL|\d+/\d+)\s*(?:\n|$)", re.IGNORECASE)
_FUSS_LINE = re.compile(r"^(mit|ohne)$", re.IGNORECASE)
_GESAMT_PATTERNS = [
    re.compile(r"(?i)gesamt\s*total\s*[:;]?\s*([\d\s.'’]+[.,]\d+)\s*kg"),
    re.compile(r"(?i)gesamttotal\s*[:;]?\s*([\d\s.'’]+[.,]\d+)\s*kg"),
    re.compile(r"(?i)gesamt\s*total\s*[:;]?\s*([\d\s.'’]+)\s*kg"),
]


def parse_de_number(raw: str) -> float | None:
    s = raw.strip().replace("'", "").replace("'", "").replace("’", "").replace(" ", " ").replace(" ", "")
    if not s:
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif s.count(",") == 1 and re.search(r",\d{1,3}$", s):
        left, right = s.split(",", 1)
        s = left.replace(".", "") + "." + right
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_gesamttotal_kg(text: str) -> tuple[float | None, str]:
    if not text or not text.strip():
        return None, "Kein Text extrahiert (ev. Scan-PDF)."
    candidates: list[tuple[float, int]] = []
    for pat in _GESAMT_PATTERNS:
        for m in pat.finditer(text):
            v = parse_de_number(m.group(1))
            if v is not None:
                candidates.append((v, m.start()))
    if candidates:
        candidates.sort(key=lambda x: x[1])
        v, _ = candidates[-1]
        return v, "Aus «Gesamttotal»-Zeile (letzte Fundstelle im Text)."
    for line in reversed(text.splitlines()):
        if re.search(r"gesamt\s*total", line, re.I):
            for mm in re.finditer(r"([\d\s.'’]+)\s*kg", line, re.I):
                v = parse_de_number(mm.group(1))
                if v is not None:
                    return v, "Zeile mit «Gesamttotal»."
    return None, "Kein «Gesamttotal … kg» gefunden."


def format_csv_number(v: float) -> str:
    if v == int(v):
        return str(int(v))
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _extract_section_text(text: str, start_re: re.Pattern[str], end_res: list[re.Pattern[str]]) -> str:
    m = start_re.search(text)
    if not m:
        return ""
    rest = text[m.end() :]
    end_pos = len(rest)
    for er in end_res:
        em = er.search(rest)
        if em:
            end_pos = min(end_pos, em.start())
    return rest[:end_pos]


def _bep_row(typ: str, stueck: int, hoehe_cm: int, gesamtlaenge_m: float | None, fuss: str) -> dict[str, Any]:
    return {
        "typ": typ,
        "stueck": stueck,
        "hoehe_cm": hoehe_cm,
        "gesamtlaenge_m": gesamtlaenge_m,
        "fuss": fuss.lower(),
    }


def _parse_bep_section_horizontal(section: str, typ: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in section.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.search(r"Stück", line, re.I) and re.search(r"Höhe", line, re.I):
            continue
        m = _BEP_ROW_RE.match(line)
        if not m:
            continue
        laenge = parse_de_number(m.group(3))
        rows.append(_bep_row(typ, int(m.group(1)), int(m.group(2)), laenge, m.group(4)))
    return rows


def _parse_bep_section_vertical(section: str, default_typ: str) -> list[dict[str, Any]]:
    """pypdf liefert oft eine Zelle pro Zeile (z. B. 230 / 18 / 575 / mit)."""
    lines = [ln.strip() for ln in section.splitlines() if ln.strip()]
    if not lines:
        return []
    rows: list[dict[str, Any]] = []
    current_typ = default_typ
    header_done = False
    i = 0
    while i < len(lines):
        ln = lines[i]
        if _BEP_SECTION_END.match(f"\n{ln}\n"):
            break
        if re.match(r"^STAHL$", ln, re.I) or re.match(r"^\d+/\d+$", ln):
            break
        if re.match(r"^DK$", ln, re.I):
            current_typ = TYP_DISTANZKORB
            i += 1
            continue
        if re.match(r"^StB$", ln, re.I) or re.match(r"^Stellbügel$", ln, re.I):
            current_typ = TYP_STELLBUEGEL
            i += 1
            continue
        if re.search(r"Stück", ln, re.I) or re.search(r"Fuss\s*\(DK\)", ln, re.I):
            header_done = True
            i += 1
            continue
        if not header_done and not _FUSS_LINE.match(ln):
            i += 1
            continue
        header_done = True
        fm = _FUSS_LINE.match(ln)
        if not fm:
            i += 1
            continue
        fuss = fm.group(1).lower()
        nums: list[int] = []
        j = i - 1
        while j >= 0 and len(nums) < 3:
            if re.match(r"^\d+$", lines[j]):
                nums.insert(0, int(lines[j]))
                j -= 1
            elif re.match(r"^DK$", lines[j], re.I):
                current_typ = TYP_DISTANZKORB
                j -= 1
            elif re.match(r"^StB$", lines[j], re.I):
                current_typ = TYP_STELLBUEGEL
                j -= 1
            else:
                j -= 1
        if len(nums) == 3:
            rows.append(_bep_row(current_typ, nums[0], nums[1], float(nums[2]), fuss))
        i += 1
    return rows


def _parse_bep_section(section: str, typ: str) -> list[dict[str, Any]]:
    horizontal = _parse_bep_section_horizontal(section, typ)
    if horizontal:
        return horizontal
    return _parse_bep_section_vertical(section, typ)


def extract_bep_rows(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    section_ends = [
        _STB_BLOCK_START,
        _BEP_SECTION_END,
        re.compile(r"Gesamttotal", re.I),
    ]
    dk_text = _extract_section_text(text, _DK_START, section_ends)
    out.extend(_parse_bep_section(dk_text, TYP_DISTANZKORB))
    stb_text = _extract_section_text(
        text,
        _STB_BLOCK_START,
        [_BEP_SECTION_END, re.compile(r"Gesamttotal", re.I), re.compile(r"Gesamt\s*total", re.I)],
    )
    out.extend(_parse_bep_section(stb_text, TYP_STELLBUEGEL))
    return out


def normalize_csv_row(row: dict[str, str]) -> dict[str, str]:
    out = {k: "" for k in CSV_FIELDNAMES}
    for key, val in row.items():
        k = (key or "").strip()
        v = (val or "").strip()
        if k in CSV_FIELDNAMES:
            out[k] = v
        elif k in _CSV_LEGACY_HEADERS:
            out[_CSV_LEGACY_HEADERS[k]] = v
    return out


def build_file_csv_rows(
    fid: str,
    name: str,
    text: str,
    now_iso: str,
) -> tuple[list[dict[str, str]], list[str]]:
    warnungen: list[str] = []
    kg, kg_note = extract_gesamttotal_kg(text)
    kg_str = "" if kg is None else format_csv_number(kg)
    if kg is None:
        warnungen.append(f"{name}: {kg_note}")

    bep = extract_bep_rows(text)
    if not bep:
        hinweis = "Keine DK-/StB-Zeilen gefunden."
        if kg is None:
            hinweis = f"{kg_note} {hinweis}".strip()
        return [
            {
                "Datei-ID": fid,
                "Dateiname": name,
                "Typ": "",
                "Stück": "",
                "Höhe (cm)": "",
                "Gesamtlänge (m)": "",
                "Fuss": "",
                "Gesamttotal (kg)": kg_str,
                "Aktualisiert am": now_iso,
                "Hinweis": hinweis,
            }
        ], warnungen

    rows: list[dict[str, str]] = []
    for br in bep:
        ln = br["gesamtlaenge_m"]
        ln_str = "" if ln is None else format_csv_number(float(ln))
        rows.append(
            {
                "Datei-ID": fid,
                "Dateiname": name,
                "Typ": br["typ"],
                "Stück": str(br["stueck"]),
                "Höhe (cm)": str(br["hoehe_cm"]),
                "Gesamtlänge (m)": ln_str,
                "Fuss": br["fuss"],
                "Gesamttotal (kg)": kg_str,
                "Aktualisiert am": now_iso,
                "Hinweis": kg_note if kg is None else "",
            }
        )
    return rows, warnungen


def parse_index_csv(content: str) -> dict[str, list[dict[str, str]]]:
    by_file: dict[str, list[dict[str, str]]] = {}
    if not content.strip():
        return by_file
    reader = csv.DictReader(io.StringIO(content))
    for row in reader:
        norm = normalize_csv_row(row)
        fid = norm.get("Datei-ID", "").strip()
        if not fid:
            continue
        by_file.setdefault(fid, []).append(norm)
    return by_file


def render_index_csv(rows_by_file: dict[str, list[dict[str, str]]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
    writer.writeheader()
    for file_rows in rows_by_file.values():
        for r in file_rows:
            writer.writerow({k: r.get(k, "") for k in CSV_FIELDNAMES})
    return buf.getvalue()


def gesamttotal_from_file_rows(file_rows: list[dict[str, str]]) -> float | None:
    for r in file_rows:
        gsk = (r.get("Gesamttotal (kg)") or "").strip()
        if gsk:
            try:
                return float(gsk.replace(",", "."))
            except ValueError:
                pass
    return None
