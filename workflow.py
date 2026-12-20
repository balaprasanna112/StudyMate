"""LangGraph workflow orchestration and LangSmith tracing for StudyMate."""

from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from pydantic import BaseModel, Field

import config
from qa import generate_answer
from quiz import generate_quiz
from study_guide import generate_study_guide

logger = config.get_logger("studymate.workflow")

# Enable LangSmith tracing if configured in .env
config.configure_langsmith()


class StudyMateState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes."""

    user_query: str
    intent: str
    topic: str
    answer: str
    citations: list[dict]
    quiz: dict | None
    study_guide: dict | None
    messages: list[dict]
    execution_path: list[str]
    error: str | None
    persist_directory: str | None
    source_filter: str | None


class IntentResult(BaseModel):
    """Structured output for user intent classification."""

    intent: Literal["qa", "quiz", "study_guide", "greeting", "unclear"] = Field(
        ...,
        description="Classified intent: qa, quiz, study_guide, greeting, or unclear.",
    )
    topic: str = Field(
        default="",
        description="Core academic topic/chapter without command words (e.g., 'Python functions' from 'Make a quiz on Python functions'). Leave empty if no topic was specified.",
    )


INTENT_PROMPT = """Classify the student's request into exactly one intent and extract the core academic topic:
- "qa": Asking a question or requesting an explanation about study material (including follow-up questions like "Give me an example" or "Explain the second line").
- "quiz": Asking to generate a quiz, MCQs, test, or practice questions (e.g., "Generate 10 MCQs about Python loops" -> topic: "Python loops").
- "study_guide": Asking for a study guide, revision guide, or detailed notes (e.g., "Prepare detailed notes about Python functions" -> topic: "Python functions").
- "greeting": Simple greeting or pleasantry (e.g., "hi", "hello", "good morning").
- "unclear": Empty, ambiguous, or missing a topic for a quiz/study guide (e.g., "Generate a quiz" with no topic -> intent: "unclear", topic: "").

Student request: {query}"""


GREETINGS = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}
INCOMPLETE_TOPICS = {
    "", "quiz", "a quiz", "generate a quiz", "make a quiz", "study guide",
    "a study guide", "create a study guide", "notes", "help", "test",
}


def _append_message(state: StudyMateState, role: str, content: str) -> list[dict]:
    """Return updated conversation history without mutating the input list."""
    history = list(state.get("messages") or [])
    history.append({"role": role, "content": content})
    return history


def _append_path(state: StudyMateState, node_name: str) -> list[str]:
    """Record the executed LangGraph node for observability and testing."""
    path = list(state.get("execution_path") or [])
    path.append(node_name)
    return path


def _reset_response_fields() -> dict:
    """Clear previous turn outputs so prior responses do not affect new requests."""
    return {
        "answer": "",
        "citations": [],
        "quiz": None,
        "study_guide": None,
        "error": None,
        "execution_path": ["classify_intent"],
    }


@traceable(name="classify_intent")
def classify_intent(state: StudyMateState, llm=None) -> StudyMateState:
    """Identify whether the user wants Q&A, a quiz, a study guide, greeting, or clarification."""
    query = (state.get("user_query") or "").strip()
    base = _reset_response_fields()
    if not query:
        return {
            **base,
            "intent": "unclear",
            "topic": "",
            "messages": _append_message(state, "user", query),
        }
    if query.lower().rstrip("!.") in GREETINGS:
        return {
            **base,
            "intent": "greeting",
            "topic": "",
            "messages": _append_message(state, "user", query),
        }
    if len(query) < 4 or query.lower().strip() in INCOMPLETE_TOPICS:
        return {
            **base,
            "intent": "unclear",
            "topic": "",
            "messages": _append_message(state, "user", query),
        }

    try:
        model = llm if llm is not None else config.get_llm(temperature=0.0)
        structured = model.with_structured_output(IntentResult)
        result = structured.invoke(INTENT_PROMPT.format(query=query))
        intent = result.intent
        topic = (result.topic or "").strip()
        if intent in {"quiz", "study_guide"} and topic.lower() in INCOMPLETE_TOPICS:
            intent = "unclear"
            topic = ""
        elif not topic and intent == "qa":
            topic = query
    except Exception as exc:
        logger.warning("Intent LLM classification fallback used: %s", exc)
        lowered = query.lower()
        topic = query
        if any(word in lowered for word in ("quiz", "mcq", "practice test", "test my knowledge")):
            intent = "quiz"
        elif any(word in lowered for word in ("study guide", "study plan", "revision guide", "detailed notes")):
            intent = "study_guide"
        elif "?" in lowered or any(
            lowered.startswith(w)
            for w in ("what", "why", "how", "when", "where", "who", "explain", "define", "describe", "compare", "give")
        ):
            intent = "qa"
        else:
            intent = "unclear"

    return {
        **base,
        "intent": intent,
        "topic": topic,
        "messages": _append_message(state, "user", query),
    }


def route_request(state: StudyMateState) -> str:
    """Route the workflow to the appropriate node based on classified intent."""
    intent = state.get("intent", "unclear")
    routes = {
        "qa": "answer_node",
        "quiz": "quiz_node",
        "study_guide": "study_guide_node",
        "greeting": "greeting_node",
        "unclear": "clarify_node",
    }
    return routes.get(intent, "clarify_node")


@traceable(name="answer_node")
def answer_node(state: StudyMateState, llm=None) -> StudyMateState:
    """Execute the RAG question-answering flow with conversation history."""
    path = _append_path(state, "answer_node")
    try:
        # Exclude the just-appended current user message from prior history
        prior_messages = list(state.get("messages") or [])[:-1]
        result = generate_answer(
            question=state.get("user_query", ""),
            llm=llm,
            persist_directory=state.get("persist_directory"),
            source_filter=state.get("source_filter"),
            chat_history=prior_messages,
        )
        return {
            "answer": result["answer"],
            "citations": result["citations"],
            "error": None,
            "execution_path": path,
            "messages": _append_message(state, "assistant", result["answer"]),
        }
    except Exception as exc:
        logger.error("answer_node error: %s", exc)
        msg = f"Question answering failed: {exc}"
        return {"error": msg, "answer": msg, "citations": [], "execution_path": path}


@traceable(name="quiz_node")
def quiz_node(state: StudyMateState, llm=None) -> StudyMateState:
    """Execute the quiz generation flow."""
    path = _append_path(state, "quiz_node")
    try:
        topic = state.get("topic") or state.get("user_query", "")
        quiz_obj = generate_quiz(
            topic=topic,
            llm=llm,
            persist_directory=state.get("persist_directory"),
            source_filter=state.get("source_filter"),
        )
        quiz_dict = quiz_obj.model_dump()
        summary = f"Generated a {len(quiz_obj.questions)}-question quiz on '{quiz_obj.topic}'."
        return {
            "quiz": quiz_dict,
            "answer": summary,
            "error": None,
            "execution_path": path,
            "messages": _append_message(state, "assistant", summary),
        }
    except Exception as exc:
        logger.error("quiz_node error: %s", exc)
        msg = f"Quiz generation failed: {exc}"
        return {"error": msg, "answer": msg, "quiz": None, "execution_path": path}


@traceable(name="study_guide_node")
def study_guide_node(state: StudyMateState, llm=None) -> StudyMateState:
    """Execute the CrewAI multi-agent study guide flow."""
    path = _append_path(state, "study_guide_node")
    try:
        topic = state.get("topic") or state.get("user_query", "")
        guide = generate_study_guide(
            topic=topic,
            llm=llm,
            persist_directory=state.get("persist_directory"),
            source_filter=state.get("source_filter"),
        )
        return {
            "study_guide": guide,
            "citations": guide.get("citations", []),
            "answer": guide.get("study_guide", ""),
            "error": None,
            "execution_path": path,
            "messages": _append_message(state, "assistant", guide.get("study_guide", "")),
        }
    except Exception as exc:
        logger.error("study_guide_node error: %s", exc)
        msg = f"Study guide generation failed: {exc}"
        return {"error": msg, "answer": msg, "study_guide": None, "execution_path": path}


@traceable(name="greeting_node")
def greeting_node(state: StudyMateState) -> StudyMateState:
    """Respond to user greetings politely and guide them to StudyMate features."""
    path = _append_path(state, "greeting_node")
    reply = (
        "Hello! I'm StudyMate, your AI course assistant. "
        "Ask a question about your uploaded PDF, request a quiz on a topic, or ask for a chapter study guide."
    )
    return {
        "answer": reply,
        "citations": [],
        "error": None,
        "execution_path": path,
        "messages": _append_message(state, "assistant", reply),
    }


@traceable(name="clarify_node")
def clarify_node(state: StudyMateState) -> StudyMateState:
    """Ask a follow-up clarification question when user intent or topic is unclear."""
    path = _append_path(state, "clarify_node")
    clarification = (
        "Could you clarify your request and specify the topic or chapter? "
        "For example: 'Explain Python functions', 'Generate 5 MCQs about Python loops', "
        "or 'Create a study guide for Python classes'."
    )
    return {
        "answer": clarification,
        "citations": [],
        "error": None,
        "execution_path": path,
        "messages": _append_message(state, "assistant", clarification),
    }


def build_graph(llm=None):
    """Build and compile the StudyMate LangGraph workflow."""
    graph = StateGraph(StudyMateState)

    graph.add_node("classify_intent", lambda s: classify_intent(s, llm=llm))
    graph.add_node("answer_node", lambda s: answer_node(s, llm=llm))
    graph.add_node("quiz_node", lambda s: quiz_node(s, llm=llm))
    graph.add_node("study_guide_node", lambda s: study_guide_node(s, llm=llm))
    graph.add_node("greeting_node", greeting_node)
    graph.add_node("clarify_node", clarify_node)

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        route_request,
        {
            "answer_node": "answer_node",
            "quiz_node": "quiz_node",
            "study_guide_node": "study_guide_node",
            "greeting_node": "greeting_node",
            "clarify_node": "clarify_node",
        },
    )

    graph.add_edge("answer_node", END)
    graph.add_edge("quiz_node", END)
    graph.add_edge("study_guide_node", END)
    graph.add_edge("greeting_node", END)
    graph.add_edge("clarify_node", END)

    return graph.compile()
