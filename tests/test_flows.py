"""Automated tests for StudyMate document processing, QA, quiz, agents, and workflow."""

from pathlib import Path
from unittest.mock import patch
import pytest
from crewai import LLM
from langchain_core.documents import Document

from document import (
    delete_document,
    extract_text,
    get_document_stats,
    load_pdf,
    process_pdf,
    search_documents,
    split_documents,
)
from qa import (
    RelevanceCheck,
    _build_search_variants,
    _format_context,
    _get_format_instruction,
    _strip_format_request,
    filter_bibliography_chunks,
    generate_answer,
    get_citations,
    retrieve_context,
)
from quiz import Quiz, QuizQuestion, generate_quiz, validate_quiz
from study_guide import generate_study_guide, researcher_agent, reviewer_agent, writer_agent
from workflow import IntentResult, build_graph, classify_intent, route_request

# 25-question evaluation dataset for LangSmith (Phase 7)
EVAL_DATASET = [
    {"question": "What is photosynthesis?", "reference": "The process by which plants convert light energy into chemical energy."},
    {"question": "Where does photosynthesis occur in plant cells?", "reference": "In the chloroplasts."},
    {"question": "What are the two main stages of photosynthesis?", "reference": "Light-dependent reactions and the Calvin cycle."},
    {"question": "What gas is absorbed by plants during photosynthesis?", "reference": "Carbon dioxide (CO2)."},
    {"question": "What gas is released as a byproduct of photosynthesis?", "reference": "Oxygen (O2)."},
    {"question": "What is cellular respiration?", "reference": "The metabolic process that converts glucose into ATP energy."},
    {"question": "Which organelle is known as the powerhouse of the cell?", "reference": "The mitochondrion."},
    {"question": "What is the primary energy currency of the cell?", "reference": "Adenosine triphosphate (ATP)."},
    {"question": "What is osmosis?", "reference": "The movement of water molecules across a semipermeable membrane."},
    {"question": "What is diffusion?", "reference": "The net movement of molecules from higher to lower concentration."},
    {"question": "What is the difference between prokaryotic and eukaryotic cells?", "reference": "Eukaryotic cells have a membrane-bound nucleus; prokaryotic cells do not."},
    {"question": "What does DNA stand for?", "reference": "Deoxyribonucleic acid."},
    {"question": "What are the four nitrogenous bases in DNA?", "reference": "Adenine, thymine, cytosine, and guanine."},
    {"question": "What is transcription in molecular biology?", "reference": "The synthesis of mRNA from a DNA template."},
    {"question": "What is translation in molecular biology?", "reference": "The synthesis of proteins from an mRNA template at the ribosome."},
    {"question": "What is mitosis?", "reference": "Cell division producing two genetically identical daughter cells."},
    {"question": "What is meiosis?", "reference": "Cell division producing four genetically diverse gametes with half the chromosome number."},
    {"question": "What is an enzyme?", "reference": "A biological catalyst that speeds up chemical reactions."},
    {"question": "What factors affect enzyme activity?", "reference": "Temperature, pH, and substrate concentration."},
    {"question": "What is Newton's first law of motion?", "reference": "An object remains at rest or in uniform motion unless acted on by a net external force."},
    {"question": "What is Newton's second law of motion?", "reference": "Force equals mass times acceleration (F = ma)."},
    {"question": "What is Newton's third law of motion?", "reference": "For every action, there is an equal and opposite reaction."},
    {"question": "What is kinetic energy?", "reference": "The energy an object possesses due to its motion."},
    {"question": "What is potential energy?", "reference": "Stored energy due to an object's position or state."},
    {"question": "What is the law of conservation of energy?", "reference": "Energy cannot be created or destroyed, only transformed from one form to another."},
]


def _create_sample_pdf(pdf_path: Path, pages_text: list[str]) -> None:
    """Write a minimal valid multi-page PDF containing the given page strings."""
    objects: list[bytes] = []
    page_ids: list[int] = []

    # Object 1: Catalog, Object 2: Pages, Object 3: Font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(b"")  # placeholder for Pages
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    next_id = 4
    for text in pages_text:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        content_id = next_id
        page_id = next_id + 1
        next_id += 2

        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        )
        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode("latin-1")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>\nendobj\n".encode("latin-1")

    pdf_bytes = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf_bytes))
        pdf_bytes.extend(obj)

    xref_pos = len(pdf_bytes)
    pdf_bytes.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        pdf_bytes.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf_bytes.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    pdf_path.write_bytes(bytes(pdf_bytes))


class _FakeResponse:
    def __init__(self, content: str):
        self.content = content


class _FakeLLM:
    """Minimal mock LLM supporting invoke() and with_structured_output()."""

    def __init__(self, text_response: str = "Mock answer", structured_response=None, relevance_response=None):
        self.text_response = text_response
        self.structured_response = structured_response
        self.relevance_response = relevance_response or RelevanceCheck(
            is_sufficient=True,
            relevant_chunk_indices=[0],
            reason="Relevant excerpt found.",
        )

    def invoke(self, _messages):
        return _FakeResponse(self.text_response)

    def with_structured_output(self, schema):
        target = self.relevance_response if schema is RelevanceCheck else self.structured_response

        class _Structured:
            def invoke(self_inner, _messages):
                return target

        return _Structured()


def test_eval_dataset_count():
    assert len(EVAL_DATASET) == 25


def test_search_variant_and_section_metadata():
    variants = _build_search_variants(
        "What does Newton's second law explain?",
        "Newton second law force acceleration",
    )
    assert len(variants) >= 2
    assert "Newton second law force acceleration" in variants
    assert "exactly 10 separate lines" in _get_format_instruction(
        "Explain Python in 10 lines"
    )
    assert _strip_format_request("Explain Python in 10 lines") == "Explain Python"

    cleaned = extract_text([
        Document(
            page_content="CHAPTER 2\nNewton's second law explains force and acceleration.",
            metadata={"source": "physics.pdf", "page_number": 2},
        )
    ])
    assert cleaned[0].metadata["section"] == "CHAPTER 2"


def test_answer_context_is_bounded():
    documents = [
        Document(
            page_content="A" * 5000,
            metadata={"source": "large.pdf", "page_number": index + 1},
        )
        for index in range(20)
    ]
    context = _format_context(documents)
    assert len(context) <= 28000
    assert "[Source: large.pdf, Page 1]" in context
    assert "[Source: large.pdf, Page 13]" not in context


def test_pdf_extraction_chunking_and_vector_retrieval(tmp_path):
    pdf_file = tmp_path / "biology_notes.pdf"
    _create_sample_pdf(
        pdf_file,
        [
            "Photosynthesis converts sunlight into chemical energy inside plant chloroplasts.",
            "Mitochondria generate ATP during cellular respiration in eukaryotic cells.",
        ],
    )

    pages = load_pdf(str(pdf_file))
    assert len(pages) == 2
    assert pages[0].metadata["page_number"] == 1
    assert pages[1].metadata["page_number"] == 2
    assert pages[0].metadata["source"] == "biology_notes.pdf"

    cleaned = extract_text(pages)
    assert len(cleaned) == 2

    chunks = split_documents(cleaned, chunk_size=60, chunk_overlap=10)
    assert len(chunks) >= 2

    chroma_dir = str(tmp_path / "chroma_test")
    stored_count = process_pdf(str(pdf_file), persist_directory=chroma_dir)
    assert stored_count >= 2

    results = search_documents("How do plants make chemical energy?", k=2, persist_directory=chroma_dir)
    assert len(results) >= 1
    assert any("chloroplasts" in doc.page_content.lower() for doc in results)


def test_qa_grounding_and_citations(tmp_path):
    pdf_file = tmp_path / "physics.pdf"
    _create_sample_pdf(
        pdf_file,
        ["Newton second law states that force equals mass times acceleration."],
    )
    chroma_dir = str(tmp_path / "chroma_qa")
    process_pdf(str(pdf_file), persist_directory=chroma_dir)

    docs = retrieve_context("force and acceleration", k=2, persist_directory=chroma_dir)
    assert len(docs) >= 1

    citations = get_citations(docs)
    assert citations == [{"source": "physics.pdf", "page_number": 1}]

    fake_llm = _FakeLLM(text_response="Force equals mass times acceleration (Page 1).")
    result = generate_answer("What is Newton's second law?", llm=fake_llm, persist_directory=chroma_dir)
    assert result["grounded"] is True
    assert isinstance(result["answer"], str)
    assert "Page 1" in result["answer"]
    assert result["citations"] == [{"source": "physics.pdf", "page_number": 1}]

    # List-of-blocks response (returned by newer Gemini models) should also become plain text
    block_llm = _FakeLLM(
        text_response=[{"type": "text", "text": "Force equals mass times acceleration (Page 1).", "extras": {"signature": "abc"}}]
    )
    block_result = generate_answer("What is Newton's second law?", llm=block_llm, persist_directory=chroma_dir)
    assert isinstance(block_result["answer"], str)
    assert block_result["answer"] == "Force equals mass times acceleration (Page 1)."

    # Missing index should clearly indicate insufficient information
    empty_result = generate_answer("What is Newton's second law?", llm=fake_llm, persist_directory=str(tmp_path / "missing"))
    assert empty_result["grounded"] is False
    assert "do not contain sufficient information" in empty_result["answer"]


def test_quiz_validation_and_generation(tmp_path):
    valid_quiz = Quiz(
        topic="Biology",
        questions=[
            QuizQuestion(
                question="Where does photosynthesis occur?",
                options=["Nucleus", "Chloroplast", "Ribosome", "Golgi body"],
                correct_answer="Chloroplast",
                explanation="Photosynthesis occurs in chloroplasts (Page 1).",
            )
        ],
    )
    validated = validate_quiz(valid_quiz.model_dump())
    assert validated.topic == "Biology"
    assert len(validated.questions) == 1

    with pytest.raises(Exception):
        validate_quiz(
            {
                "topic": "Invalid",
                "questions": [
                    {
                        "question": "Bad?",
                        "options": ["A", "B", "C", "D"],
                        "correct_answer": "Z",
                        "explanation": "Not in options.",
                    }
                ],
            }
        )

    pdf_file = tmp_path / "bio.pdf"
    _create_sample_pdf(
        pdf_file,
        ["Photosynthesis is the process by which plants convert sunlight into chemical energy inside chloroplasts."],
    )
    chroma_dir = str(tmp_path / "chroma_quiz")
    process_pdf(str(pdf_file), persist_directory=chroma_dir)

    fake_llm = _FakeLLM(structured_response=valid_quiz)
    generated = generate_quiz("Photosynthesis", num_questions=1, llm=fake_llm, persist_directory=chroma_dir)
    assert generated.questions[0].correct_answer == "Chloroplast"


def test_study_guide_agents_and_execution(tmp_path):
    dummy_llm = LLM(model="gemini/gemini-2.5-flash", api_key="test-key")
    r = researcher_agent(llm=dummy_llm)
    w = writer_agent(llm=dummy_llm)
    rev = reviewer_agent(llm=dummy_llm)
    assert r.role == "Academic Researcher"
    assert w.role == "Study Guide Writer"
    assert rev.role == "Academic Reviewer"

    pdf_file = tmp_path / "ch4.pdf"
    _create_sample_pdf(pdf_file, ["Chapter 4 covers cellular respiration and ATP production."])
    chroma_dir = str(tmp_path / "chroma_guide")
    process_pdf(str(pdf_file), persist_directory=chroma_dir)

    with patch("study_guide.Crew") as mock_crew_cls:
        mock_crew_cls.return_value.kickoff.return_value = "Verified Chapter 4 Study Guide: ATP is produced in mitochondria."
        result = generate_study_guide(
            "Chapter 4",
            llm=dummy_llm,
            persist_directory=chroma_dir,
            validation_llm=_FakeLLM(),
        )
        assert result["sufficient"] is True
        assert "Chapter 4" in result["study_guide"]
        assert result["citations"] == [{"source": "ch4.pdf", "page_number": 1}]


def test_langgraph_workflow_routing(tmp_path):
    pdf_file = tmp_path / "notes.pdf"
    _create_sample_pdf(pdf_file, ["Osmosis is the movement of water across a membrane."])
    chroma_dir = str(tmp_path / "chroma_wf")
    process_pdf(str(pdf_file), persist_directory=chroma_dir)

    assert route_request({"intent": "qa"}) == "answer_node"
    assert route_request({"intent": "quiz"}) == "quiz_node"
    assert route_request({"intent": "study_guide"}) == "study_guide_node"
    assert route_request({"intent": "greeting"}) == "greeting_node"
    assert route_request({"intent": "unclear"}) == "clarify_node"

    graph = build_graph(llm=_FakeLLM(structured_response=IntentResult(intent="unclear")))

    # Greeting intent routes to greeting_node
    greet_out = graph.invoke({"user_query": "hello", "persist_directory": chroma_dir})
    assert greet_out["intent"] == "greeting"
    assert "studymate" in greet_out["answer"].lower()

    # Unclear intent triggers follow-up clarification
    unclear_state = classify_intent({"user_query": "xyz"})
    assert unclear_state["intent"] == "unclear"

    out = graph.invoke({"user_query": "xyz", "persist_directory": chroma_dir})
    assert out["intent"] == "unclear"
    assert "clarify" in out["answer"].lower()

    # Incomplete quiz request without topic triggers clarification
    incomplete_out = graph.invoke({"user_query": "Generate a quiz", "persist_directory": chroma_dir})
    assert incomplete_out["intent"] == "unclear"
    assert incomplete_out["execution_path"] == ["classify_intent", "clarify_node"]

    # QA intent routes to answer_node and clears previous quiz/study_guide state
    qa_llm = _FakeLLM(
        text_response="Osmosis moves water across a membrane (Page 1).",
        structured_response=IntentResult(intent="qa", topic="osmosis"),
    )
    qa_graph = build_graph(llm=qa_llm)
    qa_out = qa_graph.invoke(
        {
            "user_query": "What is osmosis?",
            "persist_directory": chroma_dir,
            "quiz": {"topic": "Old Quiz", "questions": []},
        }
    )
    assert qa_out["intent"] == "qa"
    assert qa_out["execution_path"] == ["classify_intent", "answer_node"]
    assert qa_out["quiz"] is None
    assert "Osmosis" in qa_out["answer"]


def test_multi_pdf_isolation_deduplication_and_deletion(tmp_path):
    pdf1 = tmp_path / "python_doc.pdf"
    pdf2 = tmp_path / "biology_doc.pdf"
    _create_sample_pdf(
        pdf1,
        ["Python uses indentation to define code blocks and functions are defined with def."],
    )
    _create_sample_pdf(
        pdf2,
        ["Mitochondria produce ATP energy inside eukaryotic cells during respiration."],
    )

    chroma_dir = str(tmp_path / "chroma_multi")
    process_pdf(str(pdf1), persist_directory=chroma_dir)
    # Re-indexing same PDF should not duplicate chunks
    process_pdf(str(pdf1), persist_directory=chroma_dir)
    process_pdf(str(pdf2), persist_directory=chroma_dir)

    stats = get_document_stats(persist_directory=chroma_dir)
    assert [s["source"] for s in stats] == ["biology_doc.pdf", "python_doc.pdf"]

    bio_only = search_documents("Python indentation", k=4, persist_directory=chroma_dir, source_filter="biology_doc.pdf")
    assert all(doc.metadata.get("source") == "biology_doc.pdf" for doc in bio_only)

    deleted = delete_document("biology_doc.pdf", persist_directory=chroma_dir, remove_file=False)
    assert deleted >= 1
    assert [s["source"] for s in get_document_stats(persist_directory=chroma_dir)] == ["python_doc.pdf"]
