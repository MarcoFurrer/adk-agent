import asyncio
import json
import logging
from datetime import timedelta

from firebase_admin import firestore, storage
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from google.cloud.firestore_v1.vector import Vector
from google.adk.tools.tool_context import ToolContext

from common.access import _embed_query, check_project_access
from common.env import FIREBASE_PROJECT_ID, FIREBASE_STORAGE_BUCKET

_RANKER_CONFIG = f"projects/{FIREBASE_PROJECT_ID}/locations/global/rankingConfigs/default_ranking_config"
_RANKER_MODEL = "semantic-ranker-default-004"
_VECTOR_K = 20   # wider net — reranker filters down to top_k
_RERANK_TOP_K = 5

bucket_name = FIREBASE_STORAGE_BUCKET


async def _rerank(query: str, docs: list[dict], top_k: int = _RERANK_TOP_K) -> list[dict]:
    """Rerank candidates using Vertex AI Ranking API. Falls back to original order on error."""
    if not docs:
        return docs
    if len(docs) <= top_k:
        return docs

    try:
        from google.cloud import discoveryengine_v1alpha as de

        client = de.RankServiceClient()
        records = [
            de.RankingRecord(id=str(i), content=doc["content"][:2048])
            for i, doc in enumerate(docs)
        ]
        response = await asyncio.to_thread(
            client.rank,
            request=de.RankRequest(
                ranking_config=_RANKER_CONFIG,
                model=_RANKER_MODEL,
                top_n=top_k,
                query=query,
                records=records,
            ),
        )
        ranked_ids = [
            int(r.id)
            for r in sorted(response.records, key=lambda r: r.score, reverse=True)
        ]
        return [docs[i] for i in ranked_ids if i < len(docs)]
    except Exception as e:
        logging.warning(f"Reranking failed, returning unranked top-{top_k}: {e}")
        return docs[:top_k]


async def search_knowledge_base(query: str) -> str:
    """In der globalen Wissensdatenbank suchen (eigene Dateien und veröffentlichte Fachunterlagen).

    Nutze dies wenn der Nutzer Fragen zu technischen Details, Normen, Handbüchern oder
    allgemeinen Projektunterlagen stellt. Sucht über alle Dokumente hinweg, nicht
    projektspezifisch. Für projektgebundene Dokumente → search_knowledge_base_by_project.
    """
    db = firestore.client()
    query_vector = await _embed_query(query)

    vector_query = db.collection("knowledgebase").where(
        "metadata.showInConcreteAI", "==", True
    ).find_nearest(
        vector_field="embedding",
        query_vector=Vector(query_vector),
        limit=_VECTOR_K,
        distance_measure=DistanceMeasure.COSINE,
    )
    docs = await asyncio.to_thread(lambda: list(vector_query.stream()))

    if not docs:
        return json.dumps({"content": "No relevant documents found."})

    citations = [
        {
            "doc_id": doc.id,
            "source": (meta := (data := doc.to_dict()).get("metadata", {})).get("source", meta.get("doc_id", "Unknown")),
            "content": data.get("page_content", data.get("content", "")),
            "metadata": meta,
        }
        for doc in docs
    ]

    citations = await _rerank(query, citations)
    return json.dumps({"results": citations})


async def _resolve_chunk_images(images: list[dict]) -> tuple[list[str], list[str]]:
    signed = await asyncio.gather(
        *[_signed_url_for_blob(img["blob_path"]) for img in images],
        return_exceptions=True,
    )
    gcs = [f"gs://{bucket_name}/{img['blob_path']}" for img in images]
    return [s if not isinstance(s, Exception) else "" for s in signed], gcs


async def _signed_url_for_blob(blob_path: str) -> str:
    import google.auth
    import google.auth.transport.requests

    credentials, _ = await asyncio.to_thread(
        google.auth.default,
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    await asyncio.to_thread(credentials.refresh, google.auth.transport.requests.Request())
    bucket_obj = storage.bucket(bucket_name)
    blob = bucket_obj.blob(blob_path)
    return await asyncio.to_thread(
        blob.generate_signed_url,
        timedelta(minutes=15),
        method="GET",
        version="v4",
        service_account_email=credentials.service_account_email,
        access_token=credentials.token,
    )


async def search_lernmedien(query: str, k: int = 5, tool_context: ToolContext = None) -> list | str:
    """In der Lernmedien-Wissensdatenbank suchen (Schulungsunterlagen, Fachliteratur, Anleitungen).

    Nutze dies wenn der Nutzer Fragen zu Lernmaterialien, Schulungsunterlagen oder
    fachlichen Grundlagen stellt. Sucht in der separaten Lernmedien-Sammlung.
    Für projektgebundene Dokumente → search_knowledge_base_by_project.
    """
    if not (tool_context.state or {}).get("lernmedien"):
        return json.dumps({"error": "Kein Zugriff. Lernmedien-Abo erforderlich."})

    db = firestore.client()

    try:
        query_vector = await _embed_query(query)
    except Exception as e:
        return json.dumps({"error": f"Embedding failed: {e}"})

    try:
        vector_query = db.collection("lernmedien").find_nearest(
            vector_field="embedding",
            query_vector=Vector(query_vector),
            limit=_VECTOR_K,
            distance_measure=DistanceMeasure.COSINE,
        )
        docs = await asyncio.to_thread(lambda: list(vector_query.stream()))
    except Exception as e:
        return json.dumps({"error": f"Vector query failed: {e}"})

    if not docs:
        return json.dumps({"content": "No relevant learning materials found."})

    raw_citations = []
    for doc in docs:
        data = doc.to_dict()
        if not data:
            continue
        meta = data.get("metadata", {})
        raw_citations.append({
            "doc_id": doc.id,
            "source": meta.get("source", "Unknown"),
            "content": data.get("page_content", ""),
            "metadata": meta,
            "_data": data,
        })

    reranked = await _rerank(query, raw_citations, top_k=k)

    llm_blocks: list[dict] = []
    frontend_citations: list[dict] = []

    for citation in reranked:
        data = citation["_data"]
        meta = data.get("metadata", {})
        page_content = data.get("page_content", "")
        source = meta.get("source", "Unknown")
        images = meta.get("images", [])

        signed_urls, gcs_uris = await _resolve_chunk_images(images)

        frontend_content = page_content
        for i, url in enumerate(signed_urls):
            if url:
                frontend_content = frontend_content.replace(f"lernmedien-image://{i}", url)

        frontend_citations.append({
            "doc_id": citation["doc_id"],
            "source": source,
            "content": frontend_content,
            "metadata": meta,
        })

        llm_blocks.append({"type": "text", "text": f"[Lernmedien – {source}]\n{page_content}"})
        for uri in gcs_uris:
            llm_blocks.append({"type": "image_url", "image_url": {"url": uri}})

    return json.dumps({"results": frontend_citations, "llm_context": llm_blocks})


@check_project_access(required_role="viewer")
async def search_knowledge_base_by_project(
    query: str, project_id: str, tool_context: ToolContext = None, _user_info: dict = None
) -> str:
    """Gezielt in den Dokumenten eines Projekts suchen (Verträge, Devis, SIA, Offerten).

    Nutze dies bei Vertragsprüfungen, Devis-Analysen und Conversion-Bewertungen.
    Gibt nur Dokumente zurück, die der Nutzer lesen darf (Rollen-/User-basiert).
    Für die globale Wissensdatenbank → search_knowledge_base.
    """
    uid = _user_info["uid"]
    user_role = _user_info["role"]

    db = firestore.client()
    query_vector = await _embed_query(query)

    collection_ref = db.collection("projects").document(project_id).collection("knowledgebase")

    def run_queries():
        role_q = collection_ref.where(
            "metadata.roleAllowedRead", "array_contains", user_role
        ).find_nearest(
            vector_field="embedding",
            query_vector=Vector(query_vector),
            limit=10,
            distance_measure=DistanceMeasure.COSINE,
        )
        user_q = collection_ref.where(
            "metadata.userAllowedRead", "array_contains", uid
        ).find_nearest(
            vector_field="embedding",
            query_vector=Vector(query_vector),
            limit=10,
            distance_measure=DistanceMeasure.COSINE,
        )
        seen = set()
        merged = []
        for doc in [*role_q.stream(), *user_q.stream()]:
            if doc.id not in seen:
                seen.add(doc.id)
                merged.append(doc)
        return merged

    docs = await asyncio.to_thread(run_queries)
    if not docs:
        return json.dumps({"content": "No relevant documents found."})

    citations = [
        {
            "doc_id": doc.id,
            "source": meta.get("source", meta.get("file_id", "Unknown")),
            "content": data.get("page_content", data.get("content", "")),
            "metadata": meta,
        }
        for doc in docs
        if (data := doc.to_dict()) and (meta := data.get("metadata", {}))
    ]

    citations = await _rerank(query, citations)
    return json.dumps({"results": citations})


# --- Tools only used by chatbot-style integrations (not registered in my_agent) ---

async def search_knowledge_base_by_integration(query: str, tool_context: ToolContext = None) -> str:
    """Search the integration knowledge base for information relevant to the user's
    question. Only answers questions that can be grounded in documents the site owner
    has enabled for this integration.
    """
    uid = tool_context.user_id if tool_context else None
    if not uid:
        return json.dumps({"content": "No knowledge base configured for this integration."})

    db = firestore.client()
    query_vector = await _embed_query(query)

    vector_query = db.collection("knowledgebase").where(
        "metadata.uid", "==", uid
    ).find_nearest(
        vector_field="embedding",
        query_vector=Vector(query_vector),
        limit=_VECTOR_K,
        distance_measure=DistanceMeasure.COSINE,
    )
    docs = await asyncio.to_thread(lambda: list(vector_query.stream()))

    if not docs:
        return json.dumps({"content": "No relevant documents found."})

    citations = [
        {
            "doc_id": doc.id,
            "source": meta.get("source", meta.get("doc_id", "Unknown")),
            "content": data.get("page_content", data.get("content", "")),
            "metadata": meta,
        }
        for doc in docs
        if (data := doc.to_dict())
        and (meta := data.get("metadata", {}))
        and meta.get("showInIntegration", True)
    ]
    if not citations:
        return json.dumps({"content": "No documents are enabled for this integration."})

    citations = await _rerank(query, citations)
    return json.dumps({"results": citations})


async def get_document_signed_url(file_doc_id: str, doc_name: str = "", tool_context: ToolContext = None) -> str:
    """Generate a short-lived signed URL for a knowledge base document so the user can open it.

    Call this when you want to provide the user with a clickable link to an original document
    you cited. Pass the value of result['metadata']['doc_id'] from a
    search_knowledge_base_by_integration result — NOT the outer 'doc_id' field.
    Optionally pass doc_name (the human-readable filename) so the link label is meaningful.
    Returns a pre-formatted markdown link valid for 15 minutes — embed it verbatim in your response.
    """
    uid = tool_context.user_id if tool_context else None
    if not uid:
        return json.dumps({"error": "Cannot generate link: no authenticated user."})
    if not file_doc_id:
        return json.dumps({"error": "Missing file_doc_id."})

    storage_path = f"users/{uid}/knowledgebase/{file_doc_id}"
    try:
        import google.auth
        import google.auth.transport.requests

        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        await asyncio.to_thread(credentials.refresh, google.auth.transport.requests.Request())

        bucket = storage.bucket(bucket_name)
        blob = bucket.blob(storage_path)
        signed_url = await asyncio.to_thread(
            blob.generate_signed_url,
            timedelta(minutes=15),
            method="GET",
            version="v4",
            service_account_email=credentials.service_account_email,
            access_token=credentials.token,
        )
    except Exception as e:
        return json.dumps({"error": f"Failed to generate link: {e}"})

    label = doc_name if doc_name else file_doc_id
    return f"[{label}]({signed_url})"
