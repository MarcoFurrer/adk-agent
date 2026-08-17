import json
from typing import Literal

from firebase_admin import firestore
from google.adk.tools.tool_context import ToolContext
from pydantic import BaseModel, Field

from common.access import _firestore_serializer, check_project_access

# ---------------------------------------------------------------------------
# Type definitions
# ---------------------------------------------------------------------------

BuildingStructureLevel = Literal[
    "areal",
    "parzelle",
    "ueberbauung",
    "gebaeude",
    "geschoss",
    "gebaeudeteil",
    "nutzungseinheit",
    "bereich",
    "raum",
    "bauobjekt",
]


class BuildingObjectField(BaseModel):
    key: str = Field(description="Field name, e.g. 'Adresse', 'Breite'")
    value: str = Field(description="Field value, e.g. '12m', 'Holz'")


class QualityAnnotation(BaseModel):
    key: str = Field(description="Parameter name, e.g. 'Farbe (innen/aussen)', 'Glas'")
    value: str | None = Field(default=None, description="Value found in the AB, or null if missing")
    status: Literal["ok", "warning", "critical", "missing"]
    comment: str = Field(description="Human-readable explanation of the status")


class FlatBuildingObject(BaseModel):
    name: str = Field(min_length=1)
    type: BuildingStructureLevel
    parent_name: str | None = Field(
        default=None,
        description="Name of the parent object. null for root. "
        "Chain: areal→parzelle→ueberbauung→gebaeude→geschoss→gebaeudeteil→"
        "nutzungseinheit→bereich→raum→bauobjekt.",
    )
    fields: list[BuildingObjectField] = Field(default_factory=list)
    quality_annotations: list[QualityAnnotation] | None = None


class FieldComparison(BaseModel):
    key: str = Field(description="Field name, e.g. 'Breite', 'Hoehe'")
    old_value: str | None = None
    new_value: str | None = None
    status: Literal["ok", "warning", "critical", "missing"]
    comment: str = Field(description="Human-readable note, e.g. '+5mm (innerhalb RF Toleranz)'")


class ComponentUpdate(BaseModel):
    component_id: str = Field(
        description="REAL Firestore document ID from get_project_components (e.g. 'aBc123xYz'). NEVER use temp IDs like 'temp-1'."
    )
    name: str = Field(min_length=1)
    type: BuildingStructureLevel
    parent_id: str | None = None
    field_comparisons: list[FieldComparison] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_flat_output(objects: list[FlatBuildingObject], source_phase: str | None = None) -> list[dict]:
    flat: list[dict] = []
    name_to_id: dict[str, str] = {}

    for i, obj in enumerate(objects):
        node_id = f"temp-{i + 1}"
        name_to_id[obj.name] = node_id
        parent_id = name_to_id.get(obj.parent_name) if obj.parent_name else None
        fields_dict = {f.key: f.value for f in obj.fields if f.key.strip()}

        node_dict: dict = {
            "id": node_id,
            "name": obj.name,
            "type": obj.type,
            "parentId": parent_id,
            "fields": fields_dict,
        }

        if obj.quality_annotations:
            annotations: dict = {}
            for qa in obj.quality_annotations:
                if qa.value is not None and qa.key not in fields_dict:
                    fields_dict[qa.key] = qa.value
                annotations[qa.key] = {"status": qa.status, "comment": qa.comment}
            node_dict["fields"] = fields_dict
            node_dict["fieldAnnotations"] = annotations
            if source_phase:
                node_dict["sourcePhase"] = source_phase

        flat.append(node_dict)
    return flat


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def propose_building_objects(
    objects: list[FlatBuildingObject],
    source_phase: str | None = None,
    quality_summary: str | None = None,
) -> str:
    """Neue Bauobjekte erstellen. SOFORT als Tool-Call aufrufen — KEINEN Text ausgeben.

    Rufe IMMER zuerst get_project_components auf. Wenn Bauobjekte existieren → propose_measurement_update.

    objects-Liste ist FLACH. parent_name für Hierarchie. Eltern vor Kindern.
    Typen (Wurzel→Blatt): areal, parzelle, ueberbauung, gebaeude, geschoss, gebaeudeteil,
    nutzungseinheit, bereich, raum, bauobjekt (Blatt: Fenster/Tür/Wand/Technik).
    Felder je Typ (Beispiele): areal(Projektname, Nutzungszone), parzelle(Parzellennummer, Fläche_m2),
    ueberbauung(Bezeichnung, EBA_Phase), gebaeude(Adresse, PLZ, Ort, Baujahr, Gebaeudetyp),
    geschoss(Bezeichnung, Geschossnummer, Hoehe_m), gebaeudeteil(Trakt, Orientierung),
    nutzungseinheit(Stockwerk, Flaeche_m2, Zimmeranzahl, Einheitsnummer),
    bereich(Verwendung, Flaeche_m2), raum(Raumtyp, Flaeche_m2, Bodenbelag),
    bauobjekt(Objekttyp, Material, Breite, Hoehe, Hersteller).

    QUALITÄTSMODUS: Bei source_phase="Qualitätsprüfung" pro Bauobjekt quality_annotations setzen.
    Pflichtparameter-Keys: "Farbe (innen/aussen)", "Glas", "Beschlag", "Wetterschenkel (WS)",
    "Kranbedarf", "Storenarbeiten", "Griffsortiment".
    Status: "ok"=definiert, "warning"=unklar, "critical"=fehlend+erforderlich, "missing"=nicht gefunden.
    Kranbedarf nur critical bei Breite>=1000mm UND Hoehe>=1800mm.
    Niemals Scores ohne echtes PDF-Dokument erfinden.
    """
    try:
        flat = _build_flat_output(objects, source_phase=source_phase)
        result: dict = {"objects": flat}

        if source_phase:
            total = sum(len(n.get("fieldAnnotations", {})) for n in flat)
            ok_count = sum(
                1 for n in flat for ann in n.get("fieldAnnotations", {}).values()
                if ann.get("status") == "ok"
            )
            result["sourcePhase"] = source_phase
            result["qualityScore"] = round((ok_count / total) * 100) if total > 0 else 0
            result["qualitySummary"] = quality_summary or ""

        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": str(e)})


@check_project_access(required_role="viewer")
def get_project_components(project_id: str, tool_context: ToolContext = None, _user_info: dict = None) -> str:
    """Bestehende Bauobjekte eines Projekts laden. IMMER ZUERST aufrufen.

    Nach diesem Aufruf SOFORT den nächsten Tool-Call machen (keinen Text ausgeben):
    - Komponenten vorhanden → propose_measurement_update.
    - Keine Komponenten → propose_building_objects.
    Gibt id, name, type, parentId, fields, sourcePhase, fieldAnnotations pro Komponente zurück.
    """
    db = firestore.client()
    docs = (
        db.collection("projects")
        .document(project_id)
        .collection("components")
        .get()
    )
    components = [
        {
            "id": d.id,
            "name": (data := d.to_dict()).get("name", ""),
            "type": data.get("type", "bauobjekt"),
            "parentId": data.get("parentId"),
            "fields": data.get("fields", {}),
            "sourcePhase": data.get("sourcePhase"),
            "fieldAnnotations": data.get("fieldAnnotations"),
        }
        for d in docs
    ]
    return json.dumps({"components": components}, default=_firestore_serializer)


def propose_measurement_update(
    source_phase: str,
    consistency_percentage: int,
    summary: str,
    updates: list[ComponentUpdate],
) -> str:
    """Bestehende Bauobjekte aktualisieren. SOFORT als Tool-Call aufrufen — KEINEN Text ausgeben.

    Nur verwenden wenn get_project_components Bauobjekte zurückgibt.
    Keine Bauobjekte → propose_building_objects verwenden.

    PDF im Chat direkt analysieren (kein read_file). PDF in Projektdateien: list_files → read_file.
    RF-Toleranzen: Breite +/-4-6mm=ok, Höhe +/-8-10mm=ok, darüber=critical. Andere Felder: exakt.
    Fehlende Daten = "missing". Fehlende Komponenten im summary erwähnen, trotzdem sofort aufrufen.

    Bei Qualitätsprüfung: source_phase="Qualitätsprüfung", consistency_percentage=Offert-Score.
    component_id MUSS die echte Firestore-ID aus get_project_components sein. Keine temp-IDs.
    """
    invalid_ids = [u.component_id for u in updates if u.component_id.startswith("temp-")]
    if invalid_ids:
        return json.dumps({
            "error": f"FEHLER: component_id darf keine temporären IDs enthalten (gefunden: {invalid_ids}). "
            "Rufe zuerst get_project_components auf und verwende die echten Firestore-IDs."
        })

    try:
        payload = {
            "source_phase": source_phase,
            "consistency_percentage": consistency_percentage,
            "summary": summary,
            "updates": [u.model_dump() for u in updates],
        }
        return json.dumps(payload)
    except Exception as e:
        return json.dumps({"error": str(e)})
