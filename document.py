"""Document processing module for StudyMate (PDF loading, chunking, embeddings, ChromaDB)."""

from functools import lru_cache
from pathlib import Path
import math
import re
from collections import Counter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

logger = config.get_logger("studymate.document")


def load_pdf(file_path: str) -> list[Document]:
    """Load a PDF file into LangChain Document objects with 1-based page metadata."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Unsupported file format '{path.suffix}'. Only .pdf files are supported."
        )
    if path.stat().st_size == 0:
        raise ValueError(f"The PDF file '{path.name}' is empty.")

    try:
        loader = PyPDFLoader(str(path))
        pages = loader.load()
    except Exception as exc:
        logger.error("Failed to load PDF '%s': %s", path.name, exc)
        raise ValueError(
            f"Could not read '{path.name}'. The file may be corrupted or password-protected."
        ) from exc

    if not pages:
        raise ValueError(f"No pages could be read from PDF: {path.name}")

    for doc in pages:
        raw_page = doc.metadata.get("page", 0)
        doc.metadata["page_number"] = int(raw_page) + 1
        doc.metadata["source"] = path.name

    return pages


def extract_text(documents: list[Document]) -> list[Document]:
    """Clean extracted page text and preserve page-layout metadata."""
    cleaned_docs: list[Document] = []
    for doc in documents:
        lines = [line.rstrip() for line in doc.page_content.splitlines()]
        text = "\n".join(line for line in lines if line.strip()).strip()
        if text:
            text = re.sub(r"[ \t]+\n", "\n", text)
            text = re.sub(r"\n{3,}", "\n\n", text)
            metadata = dict(doc.metadata)
            heading = _extract_section_heading(text)
            if heading:
                metadata["section"] = heading
            metadata["text_length"] = len(text)
            cleaned_docs.append(Document(page_content=text, metadata=metadata))
    return cleaned_docs


def _extract_section_heading(text: str) -> str:
    """Extract a short heading-like line from the beginning of a page."""
    for line in text.splitlines()[:8]:
        candidate = line.strip(" \t:-")
        if (
            3 <= len(candidate) <= 100
            and len(candidate.split()) <= 12
            and (
                candidate.isupper()
                or re.match(r"^(chapter|section|module|unit)\b", candidate, re.I)
                or re.match(r"^\d+(?:\.\d+)*[\s).:-]", candidate, re.I)
            )
        ):
            return candidate
    return ""


def split_documents(
    documents: list[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[Document]:
    """Split documents into overlapping chunks while keeping source and page metadata."""
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata)
        metadata["chunk_index"] = index
        section = metadata.get("section")
        if section:
            metadata["context_title"] = str(section)
        chunk.metadata = metadata
    return chunks


@lru_cache(maxsize=1)
def create_embeddings(model_name: str = config.EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Create and cache the Hugging Face embedding model."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def _get_vectorstore(
    persist_directory: str | None = None,
    collection_name: str = config.COLLECTION_NAME,
) -> Chroma:
    """Open the persistent ChromaDB collection."""
    persist_dir = str(persist_directory or config.CHROMA_DIR)
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=create_embeddings(),
        collection_name=collection_name,
    )


def store_documents(
    chunks: list[Document],
    persist_directory: str | None = None,
    collection_name: str = config.COLLECTION_NAME,
) -> Chroma:
    """Embed document chunks and store them in ChromaDB, replacing old chunks for the same source."""
    if not chunks:
        raise ValueError("Cannot store an empty list of document chunks.")

    vectorstore = _get_vectorstore(persist_directory, collection_name)
    sources = {
        str(chunk.metadata.get("source", ""))
        for chunk in chunks
        if chunk.metadata.get("source")
    }
    for src in sources:
        try:
            vectorstore._collection.delete(where={"source": src})
        except Exception as exc:
            logger.warning("Could not clear prior chunks for '%s': %s", src, exc)

    for chunk in chunks:
        chunk.metadata["embedding_model"] = config.EMBEDDING_MODEL
        section = chunk.metadata.get("context_title") or chunk.metadata.get("section")
        if section:
            prefix = f"Section: {section}\n"
            chunk.page_content = prefix + chunk.page_content

    vectorstore.add_documents(chunks)
    return vectorstore


def delete_document(
    source_name: str,
    persist_directory: str | None = None,
    collection_name: str = config.COLLECTION_NAME,
    remove_file: bool = True,
) -> int:
    """Delete all chunks for a PDF from ChromaDB (and optionally its file in data/)."""
    persist_dir = str(persist_directory or config.CHROMA_DIR)
    deleted_count = 0
    if Path(persist_dir).exists():
        vectorstore = _get_vectorstore(persist_dir, collection_name)
        try:
            existing = vectorstore._collection.get(where={"source": source_name})
            deleted_count = len(existing.get("ids") or [])
            if deleted_count:
                vectorstore._collection.delete(where={"source": source_name})
        except Exception as exc:
            logger.error("Failed to delete '%s' from ChromaDB: %s", source_name, exc)
            raise RuntimeError(f"Could not delete '{source_name}' from vector store.") from exc

    if remove_file:
        pdf_path = config.DATA_DIR / source_name
        if pdf_path.exists():
            pdf_path.unlink()

    return deleted_count


def get_document_stats(
    persist_directory: str | None = None,
    collection_name: str = config.COLLECTION_NAME,
) -> list[dict]:
    """Return chunk and page counts per indexed PDF from ChromaDB."""
    persist_dir = str(persist_directory or config.CHROMA_DIR)
    if not Path(persist_dir).exists():
        return []

    vectorstore = _get_vectorstore(persist_dir, collection_name)
    try:
        data = vectorstore._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
    except Exception as exc:
        logger.warning("Could not read document stats: %s", exc)
        return []

    stats: dict[str, dict] = {}
    for meta in metadatas:
        if not meta or not meta.get("source"):
            continue
        src = str(meta["source"])
        entry = stats.setdefault(src, {"source": src, "chunks": 0, "pages": set()})
        entry["chunks"] += 1
        if meta.get("page_number") is not None:
            entry["pages"].add(meta["page_number"])

    return [
        {"source": src, "chunks": info["chunks"], "pages": len(info["pages"])}
        for src, info in sorted(stats.items())
    ]


def list_indexed_sources(
    persist_directory: str | None = None,
    collection_name: str = config.COLLECTION_NAME,
) -> list[str]:
    """Return sorted unique PDF filenames currently stored in ChromaDB."""
    return [item["source"] for item in get_document_stats(persist_directory, collection_name)]


def search_documents(
    query: str,
    k: int = 4,
    persist_directory: str | None = None,
    collection_name: str = config.COLLECTION_NAME,
    source_filter: str | None = None,
) -> list[Document]:
    """Search the persisted ChromaDB index using semantic similarity without rebuilding."""
    if not query.strip():
        return []

    persist_dir = str(persist_directory or config.CHROMA_DIR)
    if not Path(persist_dir).exists():
        return []

    vectorstore = _get_vectorstore(persist_dir, collection_name)
    search_kwargs = {"filter": {"source": source_filter}} if source_filter else {}

    vector_docs = vectorstore.similarity_search(
        f"query: {query.strip()}",
        k=max(k * 3, k),
        **search_kwargs,
    )

    try:
        collection_data = vectorstore._collection.get(
            where=({"source": source_filter} if source_filter else None),
            include=["documents", "metadatas"],
        )
        lexical_docs = [
            Document(
                page_content=text,
                metadata=dict(metadata or {}),
            )
            for text, metadata in zip(
                collection_data.get("documents") or [],
                collection_data.get("metadatas") or [],
            )
            if text
        ]
    except Exception as exc:
        logger.warning("Lexical retrieval unavailable: %s", exc)
        lexical_docs = []

    candidates = _merge_hybrid_results(query, vector_docs, lexical_docs, k=k)
    candidates = _rerank_candidates(query, candidates)
    return candidates[:k]


def _tokenize(text: str) -> list[str]:
    """Create normalized lexical tokens for hybrid retrieval."""
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())


def _bm25_scores(query: str, documents: list[Document]) -> list[float]:
    """Return lightweight BM25-style scores without an extra dependency."""
    query_terms = _tokenize(query)
    if not query_terms or not documents:
        return [0.0] * len(documents)

    tokenized = [_tokenize(doc.page_content) for doc in documents]
    lengths = [len(tokens) for tokens in tokenized]
    average_length = sum(lengths) / max(len(lengths), 1)
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))

    scores: list[float] = []
    for tokens, length in zip(tokenized, lengths):
        term_frequency = Counter(tokens)
        score = 0.0
        for term in set(query_terms):
            frequency = term_frequency.get(term, 0)
            if not frequency:
                continue
            df = document_frequency.get(term, 0)
            idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            normalization = 1.2 * (1 - 0.75 + 0.75 * length / max(average_length, 1))
            score += idf * (frequency * 2.2) / (frequency + normalization)
        scores.append(score)
    return scores


def _document_key(doc: Document) -> tuple[str, int | str, str]:
    """Create a stable key used to deduplicate and preserve distinct chunks."""
    content = re.sub(r"\s+", " ", doc.page_content).strip()
    return (
        str(doc.metadata.get("source", "")),
        doc.metadata.get("page_number", ""),
        content[:500],
    )


def _merge_hybrid_results(
    query: str,
    vector_docs: list[Document],
    lexical_docs: list[Document],
    k: int,
) -> list[Document]:
    """Merge dense and lexical candidates, then apply MMR-style diversity."""
    unique: dict[tuple[str, int | str, str], Document] = {}
    for doc in vector_docs:
        unique.setdefault(_document_key(doc), doc)
    for doc in lexical_docs:
        unique.setdefault(_document_key(doc), doc)

    candidates = list(unique.values())
    bm25_scores = _bm25_scores(query, candidates)
    vector_keys = {_document_key(doc) for doc in vector_docs}
    ranked: list[tuple[float, Document]] = []

    for index, doc in enumerate(candidates):
        dense_bonus = 1.0 if _document_key(doc) in vector_keys else 0.0
        lexical_score = bm25_scores[index]
        ranked.append((dense_bonus + min(lexical_score / 4.0, 1.0), doc))

    ranked.sort(key=lambda item: item[0], reverse=True)
    selected: list[Document] = []
    selected_tokens: list[set[str]] = []
    query_terms = set(_tokenize(query))

    while ranked and len(selected) < max(k * 2, k):
        best_index = 0
        best_score = -1e9
        for index, (score, doc) in enumerate(ranked):
            terms = set(_tokenize(doc.page_content))
            overlap = (
                len(query_terms.intersection(terms)) / max(len(query_terms), 1)
                if query_terms
                else 0.0
            )
            redundancy = max(
                (
                    len(terms.intersection(existing)) / max(len(terms.union(existing)), 1)
                    for existing in selected_tokens
                ),
                default=0.0,
            )
            mmr_score = (0.7 * score) + (0.3 * overlap) - (0.45 * redundancy)
            if mmr_score > best_score:
                best_score = mmr_score
                best_index = index
        _, chosen = ranked.pop(best_index)
        selected.append(chosen)
        selected_tokens.append(set(_tokenize(chosen.page_content)))

    return selected


@lru_cache(maxsize=1)
def _get_cross_encoder(model_name: str):
    """Load an optional cross-encoder reranker on first use."""
    if not config.RERANK_ENABLED:
        return None
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(model_name)
    except Exception as exc:
        logger.warning("Cross-encoder reranking disabled: %s", exc)
        return None


def _rerank_candidates(query: str, documents: list[Document]) -> list[Document]:
    """Rerank candidates with a cross-encoder when explicitly enabled."""
    if len(documents) < 2:
        return documents

    reranker = _get_cross_encoder(config.RERANK_MODEL)
    if reranker is None:
        return documents

    try:
        pairs = [(query, doc.page_content) for doc in documents]
        scores = reranker.predict(pairs)
        ranked = sorted(
            zip(scores, documents),
            key=lambda item: float(item[0]),
            reverse=True,
        )
        return [doc for _, doc in ranked]
    except Exception as exc:
        logger.warning("Cross-encoder reranking failed: %s", exc)
        return documents


def process_pdf(
    file_path: str,
    persist_directory: str | None = None,
    collection_name: str = config.COLLECTION_NAME,
) -> int:
    """Run the full PDF ingestion pipeline and return the number of stored chunks."""
    pages = load_pdf(file_path)
    cleaned = extract_text(pages)
    chunks = split_documents(cleaned)
    if not chunks:
        raise ValueError(
            "No readable text was found in this PDF. If it is a scanned image PDF, OCR is required."
        )
    store_documents(
        chunks,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    return len(chunks)
