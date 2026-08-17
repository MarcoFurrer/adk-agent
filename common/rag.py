"""Tool factory for chatbots backed by a fixed Vertex AI RAG Engine corpus.

Direct port of langgraph-agent's tools/rag_engine.py — the retrieval logic
(Vertex AI RAG Engine `retrieval_query`, BM25 rerank, mail-chunk filtering,
signed-URL doc links) is already plain Vertex AI SDK, so it ports unchanged.
Only the tool-wrapper plumbing changes: `corpus_name` now comes from
`tool_context.state["corpusName"]` (set at session creation) instead of a
LangGraph `RunnableConfig`.
"""

import asyncio
import json
import re
from datetime import timedelta

import vertexai.preview.rag as rag
from firebase_admin import storage
from google.adk.tools.tool_context import ToolContext
from rank_bm25 import BM25Okapi

from . import firebase as _firebase  # noqa: F401  (side effect: initializes firebase_admin)
from .env import FIREBASE_STORAGE_BUCKET

_URL_FRONT_MATTER_RE = re.compile(r"^url:\s*(\S+)", re.MULTILINE)
_TOKEN_RE = re.compile(r"\w+")
_WIDE_K = 8  # smaller net → faster Vertex retrieval
_MAX_CHUNK_CHARS = 900  # prevent 200k-token blowups from full-page scrapes

# Uploaded mail dumps (large old threads) drown out clean web/PDF chunks unless the
# user explicitly asks about mail/correspondence.
_MAIL_URI_RE = re.compile(
    r"\.(eml|msg|mbox)(?:$|[?#])"
    r"|/(?:e-?mails?|mails?|korrespondenz|posteingang|postausgang|mail-export|mailarchiv|outlook)(?:/|$)"
    r"|(?:^|[/_\s-])(?:e-?mail|mail|hochdorf[-_]?mail)(?:s)?(?:[/_\s.-]|$)",
    re.I,
)
_MAIL_CONTENT_RE = re.compile(
    r"(?m)^(From|To|Cc|Bcc|Subject|Date|Message-ID|Reply-To"
    r"|Von|An|Betreff|Gesendet|Datum|Antwort an):\s+\S"
    r"|^-{2,}\s*Original Message\s*-{2,}"
    r"|^-{2,}\s*Ursprüngliche Nachricht\s*-{2,}"
    r"|wrote:\s*$"
    r"|Von meinem iPhone gesendet",
    re.I,
)
_MAILISH_NARRATIVE_RE = re.compile(
    r"\b("
    r"sehr geehrte[r]?"
    r"|mit freundlichen gr(?:ü|ue)ssen"
    r"|freundliche gr(?:ü|ue)sse"
    r"|ab dem \d{1,2}\.\s*(?:januar|februar|märz|maerz|april|mai|juni|juli|august|september|oktober|november|dezember)\s+\d{4}"
    r"|war (?:pr[äa]sident(?:in)?|mitglied|gemeinderat)"
    r"|wurde .+ mitglied"
    r")\b",
    re.I,
)
_MAIL_QUERY_RE = re.compile(
    r"\b("
    r"e-?mails?|mails?|korrespondenz|posteingang|postausgang|"
    r"mailverkehr|mailverlauf|mailthread|e-?mailverkehr|"
    r"hochdorf[- ]?mail|mailarchiv"
    r")\b",
    re.I,
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _bm25_rerank(query: str, docs: list[str], top_k: int) -> list[int]:
    bm25 = BM25Okapi([_tokenize(d) for d in docs])
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return ranked[:top_k]


def _query_wants_mail(query: str) -> bool:
    return bool(_MAIL_QUERY_RE.search(query or ""))


def _link_uri_for_ctx(ctx) -> str:
    source_uri = getattr(ctx, "source_uri", "") or ""
    text = getattr(ctx, "text", None) or ""
    front = _URL_FRONT_MATTER_RE.search(text)
    return front.group(1) if front else source_uri


def _is_public_website(link_uri: str) -> bool:
    if not link_uri:
        return False
    if link_uri.startswith("http://") or link_uri.startswith("https://"):
        return True
    low = link_uri.lower()
    return "/scraping/" in low and ("hochdorf" in low or ".ch/" in low or "_html_" in low)


def _looks_like_mail(source_uri: str, text: str) -> bool:
    uri = source_uri or ""
    if _MAIL_URI_RE.search(uri):
        return True
    name = uri.rsplit("/", 1)[-1].lower()
    if name.endswith((".eml", ".msg", ".mbox")):
        return True
    if any(tok in name for tok in ("email", "e-mail", "mail-", "-mail", "korrespondenz", "hochdorf")):
        if "mail" in name or "korrespondenz" in name or "eml" in name:
            return True
    body = (text or "")[:5000]
    if len(_MAIL_CONTENT_RE.findall(body)) >= 2:
        return True
    if not _is_public_website(uri) and not _URL_FRONT_MATTER_RE.search(text or ""):
        if len(_MAILISH_NARRATIVE_RE.findall(body)) >= 2:
            return True
    return False


def _filter_mail_contexts(contexts, query: str, exclude_mail_unless_asked: bool):
    if not exclude_mail_unless_asked or _query_wants_mail(query):
        return list(contexts)
    kept = []
    for ctx in contexts:
        source_uri = getattr(ctx, "source_uri", "") or ""
        text = getattr(ctx, "text", None) or ""
        link = _link_uri_for_ctx(ctx)
        if _looks_like_mail(source_uri, text) or _looks_like_mail(link, text):
            continue
        kept.append(ctx)
    return kept


def _citations_from_contexts(contexts, query: str, top_k: int, *, prefer_website: bool = False) -> list[dict]:
    if not contexts:
        return []

    if prefer_website and not _query_wants_mail(query):
        web = [c for c in contexts if _is_public_website(_link_uri_for_ctx(c))]
        other = [c for c in contexts if not _is_public_website(_link_uri_for_ctx(c))]
        ordered_pool = web if web else other
        if web and len(web) < top_k:
            ordered_pool = web + other
        contexts = ordered_pool

    ranked_indices = _bm25_rerank(query, [ctx.text or "" for ctx in contexts], top_k)
    if prefer_website and not _query_wants_mail(query):
        web_only = [c for c in contexts if _is_public_website(_link_uri_for_ctx(c))]
        if len(web_only) >= min(2, top_k):
            ranked_indices = _bm25_rerank(query, [ctx.text or "" for ctx in web_only], top_k)
            contexts = web_only

    citations = []
    for i in ranked_indices:
        ctx = contexts[i]
        link_uri = _link_uri_for_ctx(ctx)
        source_uri = getattr(ctx, "source_uri", "") or ""
        front_matter_url = _URL_FRONT_MATTER_RE.search(ctx.text or "")
        text = ctx.text or ""
        if len(text) > _MAX_CHUNK_CHARS:
            text = text[:_MAX_CHUNK_CHARS] + "…"
        citations.append({
            "source": link_uri if front_matter_url or _is_public_website(link_uri)
            else (source_uri.rsplit("/", 1)[-1] if source_uri else "doc"),
            "content": text,
            "metadata": {"source_uri": link_uri, "is_website": _is_public_website(link_uri)},
        })
    return citations


async def _get_document_link(source_uri: str, doc_name: str = "") -> str:
    if source_uri.startswith("http://") or source_uri.startswith("https://"):
        return f"[{doc_name or source_uri}]({source_uri})"
    if not source_uri.startswith("gs://"):
        return json.dumps({"error": "Invalid source_uri."})

    bucket_name, _, blob_path = source_uri[len("gs://"):].partition("/")
    try:
        import google.auth
        import google.auth.transport.requests

        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        await asyncio.to_thread(credentials.refresh, google.auth.transport.requests.Request())

        bucket = storage.bucket(bucket_name)
        blob = bucket.blob(blob_path)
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

    label = doc_name or blob_path.rsplit("/", 1)[-1]
    return f"[{label}]({signed_url})"


def make_rag_engine_tools(corpus_name: str, top_k: int = 5, *, exclude_mail_unless_asked: bool = False):
    """Build a (search_knowledge_base, get_document_link) tool pair for one fixed corpus."""

    async def search_knowledge_base(query: str) -> str:
        """Search the knowledge base for information relevant to the user's question.
        Only answer questions that can be grounded in the retrieved documents.
        """
        try:
            response = await asyncio.to_thread(
                rag.retrieval_query,
                rag_resources=[rag.RagResource(rag_corpus=corpus_name)],
                text=query,
                rag_retrieval_config=rag.RagRetrievalConfig(top_k=_WIDE_K),
            )
        except Exception as e:
            return json.dumps({"content": f"Knowledge base search failed: {e}"})
        contexts = _filter_mail_contexts(response.contexts.contexts, query, exclude_mail_unless_asked)
        if not contexts:
            return json.dumps({"content": "No relevant documents found."})
        citations = _citations_from_contexts(contexts, query, top_k, prefer_website=exclude_mail_unless_asked)
        return json.dumps({"results": citations})

    async def get_document_link(source_uri: str, doc_name: str = "") -> str:
        """Generate a clickable link for a document cited by search_knowledge_base.

        Pass the value of result['metadata']['source_uri'] from a search_knowledge_base
        result. Scraped web pages and website PDFs resolve to their original https URL;
        private uploads (gs://) get a short-lived signed URL.
        """
        return await _get_document_link(source_uri, doc_name)

    return search_knowledge_base, get_document_link


def make_session_rag_engine_tools(top_k: int = 5, *, exclude_mail_unless_asked: bool = False):
    """Build RAG tools that read `corpusName` from session state (set at chat_init)."""

    async def search_knowledge_base(query: str, tool_context: ToolContext) -> str:
        """Search the knowledge base for information relevant to the user's question.
        Only answer questions that can be grounded in the retrieved documents.
        """
        corpus_name = (tool_context.state or {}).get("corpusName")
        if not corpus_name:
            return json.dumps({"content": "No knowledge base configured for this integration."})

        response = await asyncio.to_thread(
            rag.retrieval_query,
            rag_resources=[rag.RagResource(rag_corpus=corpus_name)],
            text=query,
            rag_retrieval_config=rag.RagRetrievalConfig(top_k=_WIDE_K),
        )
        contexts = _filter_mail_contexts(response.contexts.contexts, query, exclude_mail_unless_asked)
        if not contexts:
            return json.dumps({"content": "No relevant documents found."})
        citations = _citations_from_contexts(contexts, query, top_k, prefer_website=exclude_mail_unless_asked)
        return json.dumps({"results": citations})

    async def get_document_link(source_uri: str, doc_name: str = "") -> str:
        """Generate a clickable link for a document cited by search_knowledge_base.

        Pass the value of result['metadata']['source_uri'] from a search_knowledge_base
        result. Scraped web pages and website PDFs resolve to their original https URL;
        private uploads (gs://) get a short-lived signed URL.
        """
        return await _get_document_link(source_uri, doc_name)

    return search_knowledge_base, get_document_link
