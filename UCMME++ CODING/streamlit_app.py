"""Streamlit interface for the telecom RAG pipeline."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

import streamlit as st
from openai import OpenAI, OpenAIError
from streamlit.errors import StreamlitSecretNotFoundError

from telcoretrieve_ucmme import Document, RAGPipeline, chunk_documents, load_documents


MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_COUNT = 20
MAX_QUERIES_PER_SESSION = 10
SUPPORTED_SUFFIXES = {".txt", ".md", ".jsonl", ".pdf"}
DEFAULT_DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _safe_filename(name: str) -> str:
    filename = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
    filename = re.sub(r'[<>:"|?*\x00-\x1f]', "_", filename)
    if not filename or filename in {".", ".."}:
        raise ValueError("An uploaded file has an invalid filename.")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type for {filename!r}. Upload TXT, MD, JSONL, or PDF.")
    if len(filename) > 160:
        filename = f"{Path(filename).stem[:140]}{suffix}"
    return filename


def load_uploaded_documents(uploaded_files: Sequence[Any]) -> list[Document]:
    if not uploaded_files:
        raise ValueError("Upload at least one source document.")
    if len(uploaded_files) > MAX_UPLOAD_COUNT:
        raise ValueError(f"Upload no more than {MAX_UPLOAD_COUNT} files at a time.")

    upload_sources: dict[str, tuple[int, str]] = {}
    total_bytes = 0
    with tempfile.TemporaryDirectory(prefix="telcoretrieve-") as directory:
        temp_root = Path(directory)
        for index, uploaded_file in enumerate(uploaded_files):
            name = _safe_filename(str(uploaded_file.name))
            payload = uploaded_file.getvalue()
            if not payload:
                raise ValueError(f"{name!r} is empty.")
            if len(payload) > MAX_FILE_BYTES:
                raise ValueError(f"{name!r} exceeds the 10 MB per-file limit.")
            total_bytes += len(payload)
            if total_bytes > MAX_TOTAL_UPLOAD_BYTES:
                raise ValueError("The combined upload exceeds the 25 MB limit.")

            temporary_name = f"{index:04d}_{name}"
            (temp_root / temporary_name).write_bytes(payload)
            upload_sources[temporary_name] = (index, name)

        loaded = load_documents(temp_root)

    documents: list[Document] = []
    seen_ids: set[str] = set()
    for document in loaded:
        source_path = Path(str(document.metadata.get("source", "")))
        source_name = source_path.name
        if source_name not in upload_sources:
            raise ValueError("Could not match an ingested document to its uploaded file.")
        index, original_name = upload_sources[source_name]
        document_id = f"upload-{index + 1}:{original_name}:{document.id}"
        if document_id in seen_ids:
            raise ValueError(
                f"Duplicate document id {document.id!r} in {original_name!r}; "
                "make the JSONL record ids unique."
            )
        seen_ids.add(document_id)
        metadata = dict(document.metadata)
        metadata["source"] = original_name
        documents.append(Document(document_id, document.text, metadata))

    return documents


def _pipeline_fingerprint(
    uploaded_files: Sequence[Any],
    *,
    chunk_size: int,
    chunk_overlap: int,
    confidence_threshold: float,
    query_expansion: bool,
    use_controller: bool,
    use_reranker: bool,
    use_dense: bool,
    dense_model: str,
    openai_api_key: str | None,
    openai_model: str,
) -> str:
    digest = hashlib.sha256()
    for uploaded_file in uploaded_files:
        digest.update(str(uploaded_file.name).encode("utf-8"))
        digest.update(b"\0")
        digest.update(uploaded_file.getvalue())
        digest.update(b"\0")
    settings = (
        chunk_size,
        chunk_overlap,
        confidence_threshold,
        query_expansion,
        use_controller,
        use_reranker,
        use_dense,
        dense_model,
        hashlib.sha256((openai_api_key or "").encode("utf-8")).hexdigest(),
        openai_model,
    )
    digest.update(repr(settings).encode("utf-8"))
    return digest.hexdigest()


def _get_openai_settings() -> tuple[str | None, str]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini"
    try:
        api_key = str(st.secrets.get("OPENAI_API_KEY", api_key)).strip()
        model = str(st.secrets.get("OPENAI_MODEL", model)).strip()
    except StreamlitSecretNotFoundError:
        pass
    return (api_key or None), (model or "gpt-4o-mini")


def _openai_answerer(api_key: str, model: str):
    client = OpenAI(api_key=api_key, max_retries=2, timeout=30.0)

    def answer(prompt: str) -> str:
        response = client.responses.create(
            model=model,
            input=prompt,
            max_output_tokens=600,
        )
        result = response.output_text.strip()
        if not result:
            raise RuntimeError("The OpenAI response did not contain answer text.")
        return result

    return answer


def _build_pipeline(
    documents: Sequence[Document],
    *,
    answerer: Callable[[str], str] | None,
    chunk_size: int,
    chunk_overlap: int,
    confidence_threshold: float,
    query_expansion: bool,
    use_controller: bool,
    use_reranker: bool,
    use_dense: bool,
    dense_model: str,
) -> RAGPipeline:
    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError("No readable text was found in the uploaded documents.")

    retrievers = ("bm25", "metadata", "dense") if use_dense else ("bm25", "metadata")
    dense_embedder = None
    if use_dense:
        from telcoretrieve_ucmme.core import SentenceTransformerEmbedder

        dense_embedder = SentenceTransformerEmbedder(dense_model)

    pipeline = RAGPipeline(
        chunks,
        dense_embedder=dense_embedder,
        answerer=answerer,
        confidence_threshold=confidence_threshold,
        retrievers=retrievers,
        use_controller=use_controller,
        use_reranker=use_reranker,
        query_expansion=query_expansion,
    )
    return pipeline


def _render_result(result, *, generation_enabled: bool, confidence_threshold: float) -> None:
    confidence = float(result.confidence.get("confidence", 0.0))
    metric_columns = st.columns(3)
    metric_columns[0].metric("Confidence", f"{confidence:.0%}")
    metric_columns[1].metric("Retrieved sources", str(len(result.hits)))
    metric_columns[2].metric("Retrieval time", f"{result.latency_ms:.0f} ms")

    if result.abstained:
        st.warning(
            f"The confidence score is below the {confidence_threshold:.0%} threshold. "
            "No answer was generated; review the evidence or refine the question."
        )
    elif result.answer:
        st.subheader("Answer")
        st.markdown(result.answer)
        if result.citation_validation.get("valid"):
            st.success("Answer citations match retrieved sources.")
        else:
            st.warning(
                "Citation validation did not pass. Check every source reference before relying on this answer."
            )
    elif not generation_enabled:
        st.info(
            "Retrieval is working, but answer generation is disabled because "
            "OPENAI_API_KEY is not configured. The retrieved evidence and prompt are available below."
        )

    with st.expander("Retrieved evidence", expanded=True):
        if not result.hits:
            st.info("No matching evidence was found.")
        for hit in result.hits:
            source = hit.document.metadata.get("source", "Uploaded document")
            page = hit.document.metadata.get("page")
            page_label = f", page {page}" if page else ""
            st.markdown(
                f"**[{hit.citation_id}]** {source}{page_label} "
                f"(score {hit.score:.3f})"
            )
            st.write(hit.document.text)

    with st.expander("Grounded prompt"):
        st.code(result.prompt, language="text")


def main() -> None:
    st.set_page_config(page_title="TelcoRetrieve UCMME++", page_icon="📡", layout="wide")
    st.title("TelcoRetrieve UCMME++")
    st.caption("Telecom document search with evidence-grounded answers and citations.")
    st.info(
        "This app is public. Uploaded files stay in the current app session and are not saved to disk. "
        "If OpenAI generation is enabled, only the question and retrieved evidence are sent to OpenAI. "
        "Do not upload confidential material."
    )

    api_key, openai_model = _get_openai_settings()
    with st.sidebar:
        st.header("Knowledge base")
        uploaded_files = st.file_uploader(
            "Upload TXT, Markdown, JSONL, or PDF documents",
            type=["txt", "md", "jsonl", "pdf"],
            accept_multiple_files=True,
        )
        st.caption("Maximum 10 MB per file, 25 MB total, and 20 files.")
        st.divider()
        top_k = st.slider("Evidence sources", min_value=1, max_value=10, value=5)
        chunk_size = st.slider("Chunk size (characters)", min_value=300, max_value=2400, value=1200, step=100)
        chunk_overlap = st.slider("Chunk overlap", min_value=0, max_value=500, value=160, step=20)
        confidence_threshold = st.slider(
            "Minimum confidence for generation",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
        )
        query_expansion = st.checkbox("Telecom query expansion", value=True)
        use_controller = st.checkbox("Adaptive retrieval routing", value=True)
        use_reranker = st.checkbox("Telecom-aware reranking", value=True)
        use_compression = st.checkbox("Compress duplicate evidence", value=True)

        try:
            from importlib.util import find_spec

            dense_available = find_spec("sentence_transformers") is not None
        except (ImportError, ValueError):
            dense_available = False
        use_dense = st.checkbox(
            "Dense semantic retrieval",
            value=False,
            disabled=not dense_available,
        )
        if not dense_available:
            st.caption("Dense retrieval is optional and is not installed on the hosted app by default.")
        dense_model = DEFAULT_DENSE_MODEL

        if api_key:
            st.success(f"OpenAI answer generation enabled ({openai_model}).")
        else:
            st.warning("OpenAI key not configured; retrieval and evidence display remain available.")

    if not uploaded_files:
        st.info("Upload one or more knowledge documents in the sidebar to get started.")
        return

    fingerprint = _pipeline_fingerprint(
        uploaded_files,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        confidence_threshold=confidence_threshold,
        query_expansion=query_expansion,
        use_controller=use_controller,
        use_reranker=use_reranker,
        use_dense=use_dense,
        dense_model=dense_model,
        openai_api_key=api_key,
        openai_model=openai_model,
    )
    bundle = st.session_state.get("rag_bundle")
    if not bundle or bundle["fingerprint"] != fingerprint:
        try:
            with st.spinner("Reading documents and preparing the retriever..."):
                documents = load_uploaded_documents(uploaded_files)
                answerer = _openai_answerer(api_key, openai_model) if api_key else None
                pipeline = _build_pipeline(
                    documents,
                    answerer=answerer,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    confidence_threshold=confidence_threshold,
                    query_expansion=query_expansion,
                    use_controller=use_controller,
                    use_reranker=use_reranker,
                    use_dense=use_dense,
                    dense_model=dense_model,
                )
        except (ImportError, OSError, RuntimeError, UnicodeDecodeError, ValueError) as error:
            st.error(f"Could not prepare the knowledge base: {error}")
            st.session_state.pop("rag_bundle", None)
            return
        bundle = {
            "fingerprint": fingerprint,
            "pipeline": pipeline,
            "document_count": len(documents),
            "chunk_count": len(pipeline.documents),
        }
        st.session_state["rag_bundle"] = bundle

    st.caption(
        f"Knowledge base ready: {bundle['document_count']} documents, "
        f"{bundle['chunk_count']} searchable chunks."
    )
    query_count = int(st.session_state.get("query_count", 0))
    st.caption(f"Query limit: {query_count}/{MAX_QUERIES_PER_SESSION} per browser session.")

    with st.form("rag_query_form"):
        question = st.text_area(
            "Ask a question about your uploaded telecom documents",
            placeholder="For example: What does TS 38.331 Release 18 specify?",
            max_chars=2000,
        )
        submitted = st.form_submit_button("Retrieve and answer", type="primary")

    if not submitted:
        return
    if not question.strip():
        st.error("Enter a question before submitting.")
        return
    query_count = int(st.session_state.get("query_count", 0))
    if query_count >= MAX_QUERIES_PER_SESSION:
        st.error(
            "This browser session reached its query limit. "
            "Set an OpenAI project spending limit before making the public app available."
        )
        return

    st.session_state["query_count"] = query_count + 1
    try:
        with st.spinner("Searching the knowledge base..."):
            result = bundle["pipeline"].query(
                question,
                top_k=top_k,
                use_compression=use_compression,
            )
    except OpenAIError as error:
        st.error(
            f"OpenAI generation failed ({type(error).__name__}). "
            "Check the configured API key, model access, and account limits."
        )
        return
    except (RuntimeError, ValueError) as error:
        st.error(f"Could not complete the query: {error}")
        return

    _render_result(
        result,
        generation_enabled=bool(api_key),
        confidence_threshold=confidence_threshold,
    )


if __name__ == "__main__":
    main()
