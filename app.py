"""Streamlit user interface for StudyMate."""

from pathlib import Path
import streamlit as st

import config
from document import delete_document, get_document_stats, process_pdf
from qa import generate_answer
from quiz import generate_quiz
from study_guide import generate_study_guide
from workflow import build_graph

st.set_page_config(page_title="StudyMate", page_icon="📚", layout="wide")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []
if "active_source" not in st.session_state:
    st.session_state.active_source = "All Indexed PDFs"
if "last_quiz" not in st.session_state:
    st.session_state.last_quiz = None
if "last_study_guide" not in st.session_state:
    st.session_state.last_study_guide = None

st.title("StudyMate – AI-Powered Course Assistant")
st.caption("Upload your textbook or lecture PDFs to ask questions, generate quizzes, and build study guides.")

doc_stats = get_document_stats()
indexed_names = [item["source"] for item in doc_stats]
if st.session_state.active_source != "All Indexed PDFs" and st.session_state.active_source not in indexed_names:
    st.session_state.active_source = "All Indexed PDFs"

# Sidebar: 1. Upload & Manage Course PDFs
with st.sidebar:
    st.header("1. Upload Course PDFs")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process Uploaded PDFs", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF file first.")
        else:
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            for uploaded in uploaded_files:
                try:
                    save_path = Path(config.DATA_DIR) / uploaded.name
                    save_path.write_bytes(uploaded.getvalue())
                    with st.spinner(f"Indexing {uploaded.name}..."):
                        chunk_count = process_pdf(str(save_path))
                    st.session_state.active_source = uploaded.name
                    st.session_state.last_quiz = None
                    st.session_state.last_study_guide = None
                    st.success(f"Indexed {uploaded.name} ({chunk_count} chunks)")
                except Exception as exc:
                    st.error(f"Failed to process {uploaded.name}: {exc}")
            st.rerun()

    if doc_stats:
        st.subheader("Indexed Documents")
        scope_options = ["All Indexed PDFs"] + indexed_names
        scope_idx = (
            scope_options.index(st.session_state.active_source)
            if st.session_state.active_source in scope_options
            else 0
        )
        st.session_state.active_source = st.selectbox(
            "Search in:", options=scope_options, index=scope_idx
        )
        for item in doc_stats:
            col_name, col_del = st.columns([3, 1])
            with col_name:
                st.write(f"- {item['source']} ({item['pages']}p, {item['chunks']} chunks)")
            with col_del:
                if st.button("🗑️", key=f"del_{item['source']}", help=f"Remove {item['source']}"):
                    try:
                        delete_document(item["source"])
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")

source_filter = (
    None
    if st.session_state.active_source == "All Indexed PDFs"
    else st.session_state.active_source
)


def _display_citations(citations: list[dict]) -> None:
    """Render source file and page references cleanly."""
    if not citations:
        return
    st.markdown("**Sources & Page References:**")
    for cite in citations:
        st.write(f"- {cite.get('source', 'PDF')} (Page {cite.get('page_number', '?')})")


tab_qa, tab_quiz, tab_guide, tab_auto = st.tabs(
    ["Ask a Question", "Generate Quiz", "Study Guide", "Auto-Route (LangGraph)"]
)

# 2. Ask a Question
with tab_qa:
    col_q1, col_q2 = st.columns([4, 1])
    with col_q1:
        st.subheader("2. Ask a Question")
    with col_q2:
        if st.button("New Chat", key="btn_clear_qa"):
            st.session_state.qa_history = []
            st.rerun()

    question = st.text_input("Enter your question about the uploaded materials:")
    if st.button("Get Answer", key="btn_qa"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Searching documents and generating answer..."):
                    result = generate_answer(
                        question,
                        source_filter=source_filter,
                        chat_history=st.session_state.qa_history,
                    )
                st.session_state.qa_history.append({"role": "user", "content": question})
                st.session_state.qa_history.append({"role": "assistant", "content": result["answer"]})
                st.markdown("### Answer")
                st.markdown(result["answer"])
                _display_citations(result.get("citations", []))
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")

# 3. Generate Quiz
with tab_quiz:
    st.subheader("3. Generate Multiple-Choice Quiz")
    quiz_topic = st.text_input("Enter a topic or chapter for the quiz:")
    c1, c2, c3 = st.columns(3)
    with c1:
        num_questions = st.number_input("Number of questions", min_value=1, max_value=15, value=5)
    with c2:
        difficulty = st.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
    with c3:
        question_type = st.selectbox(
            "Question Style",
            ["mixed", "conceptual", "scenario-based", "application-based"],
            index=0,
        )

    if st.button("Generate Quiz", key="btn_quiz"):
        if not quiz_topic.strip():
            st.warning("Please enter a topic or chapter.")
        else:
            try:
                with st.spinner("Generating quiz from uploaded materials..."):
                    quiz = generate_quiz(
                        quiz_topic,
                        num_questions=int(num_questions),
                        source_filter=source_filter,
                        difficulty=difficulty,
                        question_type=question_type,
                    )
                st.session_state.last_quiz = quiz
            except ValueError as exc:
                st.session_state.last_quiz = None
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"Error generating quiz: {exc}")

    if st.session_state.last_quiz is not None:
        quiz = st.session_state.last_quiz
        st.markdown(f"### Quiz: {quiz.topic}")
        for idx, q in enumerate(quiz.questions, start=1):
            st.markdown(f"**Q{idx}. {q.question}**")
            for opt in q.options:
                st.write(f"- {opt}")
            with st.expander(f"Show Answer & Explanation (Q{idx})"):
                st.success(f"Correct Answer: {q.correct_answer}")
                st.write(q.explanation)
                st.caption(f"Reference: {q.page_reference}")

# 4. Generate Study Guide
with tab_guide:
    st.subheader("4. Generate Chapter Study Guide (Multi-Agent CrewAI)")
    guide_topic = st.text_input("Enter a chapter or topic (e.g., 'Python classes and objects'):")
    if st.button("Generate Study Guide", key="btn_guide"):
        if not guide_topic.strip():
            st.warning("Please enter a chapter or topic.")
        else:
            try:
                with st.spinner("Running Researcher, Writer, and Reviewer agents..."):
                    guide = generate_study_guide(guide_topic, source_filter=source_filter)
                st.session_state.last_study_guide = guide
            except Exception as exc:
                st.error(f"Error generating study guide: {exc}")

    if st.session_state.last_study_guide is not None:
        guide = st.session_state.last_study_guide
        st.markdown("### Study Guide")
        if guide.get("sufficient") is False:
            st.warning(guide.get("study_guide", ""))
        else:
            st.markdown(guide.get("study_guide", ""))
            with st.expander("Researcher Notes"):
                st.markdown(guide.get("research_notes", ""))
            with st.expander("Reviewer Verification & Notes"):
                st.markdown(guide.get("review", ""))
            _display_citations(guide.get("citations", []))

# 5. Unified LangGraph Auto-Router
with tab_auto:
    col_a1, col_a2 = st.columns([4, 1])
    with col_a1:
        st.subheader("Smart Assistant (LangGraph Intent Routing)")
    with col_a2:
        if st.button("New Conversation", key="btn_clear_auto"):
            st.session_state.chat_history = []
            st.rerun()

    st.write("Ask a question, follow up, request a quiz, or ask for a study guide in natural language.")
    auto_query = st.text_input("Your request:", key="auto_query_input")
    if st.button("Run Workflow", key="btn_auto"):
        if not auto_query.strip():
            st.warning("Please enter a request.")
        else:
            try:
                graph = build_graph()
                with st.spinner("Classifying intent and running workflow..."):
                    output = graph.invoke(
                        {
                            "user_query": auto_query,
                            "messages": st.session_state.chat_history,
                            "source_filter": source_filter,
                        }
                    )
                st.session_state.chat_history = output.get("messages", st.session_state.chat_history)
                st.info(
                    f"Detected Intent: `{output.get('intent', 'unknown')}` | "
                    f"Path: `{' → '.join(output.get('execution_path', []))}`"
                )
                if output.get("error"):
                    st.error(output["error"])
                elif output.get("quiz"):
                    for idx, q in enumerate(output["quiz"]["questions"], start=1):
                        st.markdown(f"**Q{idx}. {q['question']}**")
                        for opt in q["options"]:
                            st.write(f"- {opt}")
                        with st.expander(f"Answer (Q{idx})"):
                            st.write(f"**{q['correct_answer']}** — {q['explanation']}")
                            st.caption(f"Reference: {q.get('page_reference', 'Unknown')}")
                else:
                    st.markdown(output.get("answer", ""))
                    _display_citations(output.get("citations", []))
            except Exception as exc:
                st.error(f"Workflow error: {exc}")
