"""Question answering (RAG), relevance validation, and follow-up memory for StudyMate."""

import re
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable
from pydantic import BaseModel, Field

import config
from document import search_documents

logger = config.get_logger("studymate.qa")

QA_SYSTEM_PROMPT = """You are StudyMate, an intelligent academic learning assistant.
Answer the student's question clearly and accurately using the provided textbook/lecture excerpts and recent conversation context.

Guidelines:
1. Start with a direct, complete answer rather than a summary of the excerpts.
2. Ground every factual claim in the provided excerpts and cite inline page references like (Page 64).
3. Synthesize a clear explanation from the excerpts instead of merely listing them or repeating context.
4. Combine information across multiple excerpts when the question involves multiple concepts, comparisons, or steps.
5. Build a useful explanation: define important terms, explain relationships, show a worked or illustrative example when appropriate, and end with a concise takeaway.
6. Match the depth to the question. Use headings and bullets for complex explanations, but keep simple questions clear and brief.
7. For code examples, only add code if it is needed for understanding. Label illustrative code as "Illustrative Example (not verbatim from PDF)" and explain key lines.
8. If the excerpts conflict, distinguish the positions and identify their pages.
9. Never invent PDF facts, steps, examples, or page numbers.
10. If the excerpts do not contain enough information to answer the question, clearly say:
   "The uploaded documents do not contain sufficient information to answer this question."
11. Follow the student's requested presentation format exactly. If they request a specific number of lines, paragraphs, bullets, or words, return exactly that requested format. Do not add headings, conclusions, or source lists outside the requested format unless the student also asks for them.

Presentation requirement:
{format_instruction}

Recent Conversation:
{history}

Excerpts:
{context}"""

RELEVANCE_PROMPT = """You are a strict academic relevance validator.
Determine whether the retrieved document excerpts contain substantive learning material that directly addresses the student's requested topic or question.

Requested topic or question:
"{query}"

Rules:
1. Set `is_sufficient` to True if the excerpts (individually or combined across multiple excerpts) contain real, substantive explanation or facts about "{query}".
2. Do NOT reject comparison, multi-concept, or "how do X and Y work together" questions when the relevant concepts appear across different excerpts.
3. Set `is_sufficient` to False if the excerpts are about a completely different topic, only mention a word in passing, or are just bibliography/reference entries or URLs.
4. Never substitute a different topic (for example, do not accept general Python chapters if the user asked about LangChain).
5. In `relevant_chunk_indices`, list ONLY the 0-based indices of excerpts that directly support "{query}".
6. Provide a short `reason` explaining your decision.

Excerpts:
{excerpts}"""

FOLLOWUP_PROMPT = """Given the recent conversation and a follow-up question, rewrite the follow-up into a clear, standalone search query for looking up textbook sections.
If the question is already standalone, return it unchanged.

Recent Conversation:
{history}

Follow-up question: {question}
Standalone search query:"""


class RelevanceCheck(BaseModel):
    """Structured result of topic-relevance and sufficiency validation."""

    is_sufficient: bool = Field(
        ...,
        description="True only if excerpts substantively cover the requested topic or question.",
    )
    relevant_chunk_indices: list[int] = Field(
        default_factory=list,
        description="0-based indices of excerpts that directly support the topic.",
    )
    reason: str = Field(
        ...,
        description="Short explanation of why the excerpts are sufficient or insufficient.",
    )


def _is_bibliography_chunk(doc: Document) -> bool:
    """Return True if a chunk looks like a bibliography, reference list, or link index."""
    text = doc.page_content
    lowered = text.lower()
    url_count = len(re.findall(r"https?://|www\.", lowered))
    if url_count >= 2:
        return True
    if any(
        marker in lowered
        for marker in ("bibliography", "works cited", "further reading", "isbn ")
    ):
        if url_count >= 1 or len(re.findall(r"\b(19|20)\d{2}\b", text)) >= 3:
            return True
    return False


def filter_bibliography_chunks(documents: list[Document], query: str) -> list[Document]:
    """Deduplicate chunks, drop tiny title-only fragments, and exclude bibliography chunks."""
    lowered_query = query.lower()
    include_bib = any(
        word in lowered_query
        for word in ("bibliography", "reference", "citation", "works cited")
    )
    seen: set[tuple[str, int | str, str]] = set()
    cleaned: list[Document] = []

    for doc in documents:
        content = doc.page_content.strip()
        if len(content) < 40:
            continue
        if not include_bib and _is_bibliography_chunk(doc):
            continue
        key = (
            str(doc.metadata.get("source", "")),
            doc.metadata.get("page_number", ""),
            content,
        )
        if key not in seen:
            seen.add(key)
            cleaned.append(doc)

    return cleaned


def _format_history(chat_history: list[dict] | None, max_turns: int = 6) -> str:
    """Format recent conversation messages for prompts."""
    if not chat_history:
        return "None"
    recent = chat_history[-max_turns:]
    lines = []
    for msg in recent:
        role = msg.get("role", "user").capitalize()
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:600]}")
    return "\n".join(lines) if lines else "None"


def _contextualize_query(
    question: str,
    chat_history: list[dict] | None,
    model,
) -> str:
    """Rewrite a follow-up question into a standalone search query using recent history."""
    if not chat_history:
        return question
    # Only invoke query rewriting when the question looks like a follow-up
    lowered = question.lower()
    followup_cues = (
        "example", "explain that", "second line", "first line", "above", "previous",
        "it", "this", "that", "they", "them", "more detail", "elaborate", "why?",
    )
    if len(question.split()) > 8 and not any(cue in lowered for cue in followup_cues):
        return question

    try:
        prompt = FOLLOWUP_PROMPT.format(
            history=_format_history(chat_history), question=question
        )
        resp = model.invoke(prompt)
        rewritten = _extract_response_text(resp)
        return rewritten if rewritten else question
    except Exception as exc:
        logger.warning("Follow-up query rewrite skipped: %s", exc)
        return question


@traceable(name="validate_topic_relevance")
def validate_topic_relevance(
    query: str,
    documents: list[Document],
    llm=None,
) -> tuple[bool, list[Document], str]:
    """Check whether retrieved chunks substantively cover the requested topic."""
    if not documents:
        return False, [], "No matching content was found in the uploaded documents."

    filtered_docs = filter_bibliography_chunks(documents, query)
    if not filtered_docs:
        return (
            False,
            [],
            "Only bibliography or reference entries were retrieved, not substantive learning material for this topic.",
        )

    excerpts = "\n\n".join(
        f"[{idx}] (Source: {doc.metadata.get('source', 'PDF')}, Page {doc.metadata.get('page_number', '?')})\n{doc.page_content}"
        for idx, doc in enumerate(filtered_docs)
    )

    model = llm if llm is not None else config.get_llm(temperature=0.0)
    try:
        structured_llm = model.with_structured_output(RelevanceCheck)
        result = structured_llm.invoke(
            RELEVANCE_PROMPT.format(query=query, excerpts=excerpts)
        )
    except Exception as exc:
        logger.error("Relevance validation error: %s", exc)
        raise RuntimeError(
            "Unable to validate topic relevance with the AI model. Please check your API key or network connection."
        ) from exc

    if not isinstance(result, RelevanceCheck):
        return False, [], "Could not verify topic relevance from the retrieved excerpts."

    valid_indices = [
        idx for idx in result.relevant_chunk_indices if 0 <= idx < len(filtered_docs)
    ]
    relevant_docs = [filtered_docs[idx] for idx in dict.fromkeys(valid_indices)]

    if not result.is_sufficient or not relevant_docs:
        return False, [], result.reason

    return True, relevant_docs, result.reason


def retrieve_context(
    question: str,
    k: int = 24,
    persist_directory: str | None = None,
    source_filter: str | None = None,
) -> list[Document]:
    """Retrieve the top-k candidate document chunks for a question."""
    return search_documents(
        query=question,
        k=k,
        persist_directory=persist_directory,
        source_filter=source_filter,
    )


def get_citations(documents: list[Document]) -> list[dict[str, str | int]]:
    """Extract unique, sorted source and page-number citations from retrieved chunks."""
    seen: set[tuple[str, int | str]] = set()
    citations: list[dict[str, str | int]] = []

    for doc in documents:
        source = str(doc.metadata.get("source", "Unknown PDF"))
        page = doc.metadata.get("page_number", "?")
        key = (source, page)
        if key not in seen:
            seen.add(key)
            citations.append({"source": source, "page_number": page})

    citations.sort(key=lambda item: (item["source"], str(item["page_number"])))
    return citations


def _format_context(documents: list[Document]) -> str:
    """Format retrieved chunks with source and page labels for the LLM prompt."""
    parts = []
    for doc in documents[:12]:
        source = doc.metadata.get("source", "Unknown PDF")
        page = doc.metadata.get("page_number", "?")
        section = doc.metadata.get("section") or doc.metadata.get("context_title")
        section_label = f", Section: {section}" if section else ""
        parts.append(
            f"[Source: {source}, Page {page}{section_label}]\n{doc.page_content}"
        )
    context = "\n\n---\n\n".join(parts)
    if len(context) > 28000:
        context = context[:28000].rsplit("\n\n---\n\n", 1)[0]
    return context


def _extract_response_text(response) -> str:
    """Convert an LLM response (string or list of content blocks) into plain text."""
    content = response.content if hasattr(response, "content") else response
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif (
                isinstance(block, dict)
                and block.get("type", "text") == "text"
                and "text" in block
            ):
                parts.append(str(block["text"]))
        text = "\n".join(part for part in parts if part).strip()
        if text:
            return text
    if hasattr(response, "text") and isinstance(response.text, str):
        return response.text.strip()
    return str(content).strip()


def _build_search_variants(question: str, search_query: str) -> list[str]:
    """Create a small set of related queries for better recall."""
    variants = [search_query.strip(), question.strip()]
    lowered = search_query.strip()
    if "?" in lowered:
        lowered = lowered.replace("?", "")
    if lowered:
        variants.append(f"{lowered} definition explanation")
        variants.append(f"{lowered} example usage")
    return list(dict.fromkeys(
        variant.strip()
        for variant in variants
        if variant and variant.strip()
    ))[:4]


def _deduplicate_documents(documents: list[Document]) -> list[Document]:
    """Remove repeated chunks while preserving retrieval order."""
    seen: set[tuple[str, int | str, str]] = set()
    unique: list[Document] = []
    for doc in documents:
        content = re.sub(r"\s+", " ", doc.page_content).strip()
        key = (
            str(doc.metadata.get("source", "")),
            doc.metadata.get("page_number", ""),
            content[:500],
        )
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique


def _get_format_instruction(question: str) -> str:
    """Extract a response-format request and turn it into a model instruction."""
    number_lines = re.search(
        r"\b(?:in|within|use|give|answer(?: me)? in)\s+(\d{1,3})\s+lines?\b",
        question,
        re.I,
    )
    if number_lines:
        count = int(number_lines.group(1))
        if 1 <= count <= 100:
            return (
                f"Return exactly {count} separate lines. "
                "Put each complete idea on a separate line. "
                "Do not add a heading, summary, sources section, or any extra line."
            )

    number_words = re.search(
        r"\b(?:in|within|use)\s+(\d{1,4})\s+words?\b",
        question,
        re.I,
    )
    if number_words:
        count = int(number_words.group(1))
        if 1 <= count <= 10000:
            return (
                f"Return exactly {count} words in total. "
                "Keep the answer focused and do not add extra headings or text."
            )

    number_bullets = re.search(
        r"\b(?:in|with|use|give)\s+(\d{1,3})\s+(?:bullet(?:s)?|points?)\b",
        question,
        re.I,
    )
    if number_bullets:
        count = int(number_bullets.group(1))
        if 1 <= count <= 100:
            return (
                f"Return exactly {count} bullet points. "
                "Do not add an introductory heading or extra bullets."
            )

    number_paragraphs = re.search(
        r"\b(?:in|with|use|give)\s+(\d{1,3})\s+paragraphs?\b",
        question,
        re.I,
    )
    if number_paragraphs:
        count = int(number_paragraphs.group(1))
        if 1 <= count <= 100:
            return (
                f"Return exactly {count} paragraphs, separated by blank lines. "
                "Do not add headings or extra sections."
            )

    return "No strict presentation format was requested. Respond clearly and naturally."


def _strip_format_request(question: str) -> str:
    """Remove line/word/bullet/paragraph format instructions from search text."""
    stripped = re.sub(
        r"\b(?:answer|explain|give|tell|write|respond|use|provide)\s+(?:me\s+)?"
        r"(?:in|with|within|as)\s+\d{1,4}\s+"
        r"(?:lines?|words?|bullet(?:s)?|points?|paragraphs?)\b",
        "",
        question,
        flags=re.I,
    )
    stripped = re.sub(
        r"\b(?:in|within)\s+\d{1,4}\s+(?:lines?|words?|paragraphs?)\b",
        "",
        stripped,
        flags=re.I,
    )
    return re.sub(r"\s+", " ", stripped).strip(" ,.-")


@traceable(name="generate_answer")
def generate_answer(
    question: str,
    llm=None,
    k: int = 24,
    persist_directory: str | None = None,
    source_filter: str | None = None,
    chat_history: list[dict] | None = None,
) -> dict:
    """Retrieve context, verify relevance, and generate a grounded answer with citations."""
    if not question.strip():
        raise ValueError("Please enter a valid question.")

    model = llm if llm is not None else config.get_llm(temperature=0.2)
    search_query = _contextualize_query(question, chat_history, model)
    search_topic = _strip_format_request(search_query) or search_query
    format_instruction = _get_format_instruction(question)

    docs: list[Document] = []
    for variant in _build_search_variants(question, search_topic):
        docs.extend(
            retrieve_context(
                variant,
                k=max(k // 2, 8),
                persist_directory=persist_directory,
                source_filter=source_filter,
            )
        )
    docs = _deduplicate_documents(docs)

    is_sufficient, relevant_docs, reason = validate_topic_relevance(
        query=search_topic, documents=docs, llm=model
    )
    if not is_sufficient:
        return {
            "answer": (
                "The uploaded documents do not contain sufficient information to answer this question. "
                f"{reason}"
            ).strip(),
            "citations": [],
            "grounded": False,
        }

    context_text = _format_context(relevant_docs)
    citations = get_citations(relevant_docs)
    history_text = _format_history(chat_history)

    prompt = ChatPromptTemplate.from_messages(
        [("system", QA_SYSTEM_PROMPT), ("human", "{question}")]
    )
    messages = prompt.format_messages(
        history=history_text,
        context=context_text,
        question=question,
        format_instruction=format_instruction,
    )
    try:
        response = model.invoke(messages)
    except Exception as exc:
        logger.error("Answer generation error: %s", exc)
        raise RuntimeError(
            "The AI model could not generate an answer right now. Please try again."
        ) from exc

    answer_text = _extract_response_text(response)

    if "do not contain sufficient information" in answer_text.lower():
        return {
            "answer": answer_text,
            "citations": [],
            "grounded": False,
        }

    return {
        "answer": answer_text,
        "citations": citations,
        "grounded": True,
    }
