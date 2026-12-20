"""Multi-agent study guide generation using CrewAI (Researcher, Writer, Reviewer)."""

import os
from crewai import Agent, Crew, LLM, Process, Task
from langsmith import traceable

import config
from document import search_documents
from qa import get_citations, validate_topic_relevance

logger = config.get_logger("studymate.study_guide")


def _get_crewai_llm() -> LLM:
    """Create a CrewAI LLM configured for Google Gemini."""
    api_key = os.getenv("GOOGLE_API_KEY", config.GOOGLE_API_KEY)
    if not api_key or api_key.startswith("your_"):
        raise ValueError(
            "GOOGLE_API_KEY is not configured. Please add your Gemini API key to the .env file."
        )
    model_name = os.getenv("GEMINI_MODEL", config.GEMINI_MODEL)
    if not model_name.startswith("gemini/"):
        model_name = f"gemini/{model_name}"
    return LLM(model=model_name, api_key=api_key, temperature=0.2)


def researcher_agent(llm=None) -> Agent:
    """Create the Researcher Agent that extracts and organizes key concepts."""
    return Agent(
        role="Academic Researcher",
        goal=(
            "Search the retrieved excerpts ONLY for the user's exact requested topic, "
            "extract key concepts, definitions, examples, and page references, and clearly report if sufficient information is unavailable."
        ),
        backstory=(
            "You are a meticulous academic researcher. You never substitute a different topic "
            "and never invent facts outside the provided excerpts."
        ),
        llm=llm or _get_crewai_llm(),
        verbose=False,
        allow_delegation=False,
    )


def writer_agent(llm=None) -> Agent:
    """Create the Writer Agent that turns research findings into a structured study guide."""
    return Agent(
        role="Study Guide Writer",
        goal=(
            "Create a complete, beginner-friendly Markdown study guide strictly for the user's original topic "
            "using ONLY the Researcher's findings, with clean headings, properly indented code blocks, and page references. "
            "Never substitute another topic."
        ),
        backstory=(
            "You are an experienced educator who writes clear, exam-ready study guides strictly grounded in verified research notes. "
            "If the research findings show insufficient information, you refuse to invent a guide."
        ),
        llm=llm or _get_crewai_llm(),
        verbose=False,
        allow_delegation=False,
    )


def reviewer_agent(llm=None) -> Agent:
    """Create the Reviewer Agent that checks topic relevance, accuracy, code, and citations."""
    return Agent(
        role="Academic Reviewer",
        goal=(
            "Verify technical correctness, topic relevance, completeness, Python code syntax/indentation, "
            "explanation quality, and page citation accuracy against the source excerpts. "
            "Never change the requested topic. Reject any unrelated or unsupported study guide."
        ),
        backstory=(
            "You are a strict academic fact-checker. You never replace the requested topic with another topic. "
            "If the Writer produced an unrelated guide or if information is insufficient, you reject it with 'INSUFFICIENT_INFORMATION:'."
        ),
        llm=llm or _get_crewai_llm(),
        verbose=False,
        allow_delegation=False,
    )


@traceable(name="crewai_agent_task", run_type="chain")
def _trace_crew_task(agent_role: str, summary: str, raw_output: str) -> dict:
    """Record an individual CrewAI agent task output as a LangSmith span."""
    return {"agent": agent_role, "summary": summary, "output": raw_output}


def _on_task_complete(task_output) -> None:
    """Module-level CrewAI task callback that logs each agent step to LangSmith."""
    role = str(getattr(task_output, "agent", "CrewAI Agent"))
    summary = str(getattr(task_output, "summary", ""))
    raw = str(getattr(task_output, "raw", task_output))
    _trace_crew_task(role, summary, raw)


@traceable(name="generate_study_guide")
def generate_study_guide(
    topic: str,
    llm=None,
    persist_directory: str | None = None,
    validation_llm=None,
    source_filter: str | None = None,
) -> dict:
    """Validate topic relevance, then run the sequential Researcher -> Writer -> Reviewer pipeline."""
    if not topic.strip():
        raise ValueError("Please specify a chapter or topic for the study guide.")

    docs = search_documents(
        query=topic,
        k=20,
        persist_directory=persist_directory,
        source_filter=source_filter,
    )
    is_sufficient, relevant_docs, reason = validate_topic_relevance(
        query=topic, documents=docs, llm=validation_llm
    )
    if not is_sufficient:
        return {
            "topic": topic,
            "sufficient": False,
            "research_notes": reason,
            "study_guide": (
                f"Insufficient information in the uploaded documents to create a study guide for '{topic}'. "
                f"{reason}"
            ),
            "review": f"Rejected before generation: {reason}",
            "citations": [],
        }

    source_context = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'PDF')}, Page {d.metadata.get('page_number', '?')}]\n{d.page_content}"
        for d in relevant_docs
    )
    citations = get_citations(relevant_docs)

    crew_llm = llm or _get_crewai_llm()
    researcher = researcher_agent(crew_llm)
    writer = writer_agent(crew_llm)
    reviewer = reviewer_agent(crew_llm)

    research_task = Task(
        description=(
            f"Research the exact topic '{topic}' using ONLY the excerpts below.\n"
            "Collect key concepts, definitions, rules, relevant examples/code, and page numbers.\n"
            f"If the excerpts do not actually cover '{topic}', start your response with 'INSUFFICIENT_INFORMATION:' and do not substitute another topic.\n\n"
            f"Excerpts:\n{source_context}"
        ),
        expected_output="Organized research findings with examples and page references, or 'INSUFFICIENT_INFORMATION: ...'.",
        agent=researcher,
    )

    write_task = Task(
        description=(
            f"Using ONLY the Researcher's findings, create a complete study guide for the exact topic '{topic}'.\n"
            "If the Researcher reported 'INSUFFICIENT_INFORMATION', output 'INSUFFICIENT_INFORMATION: Unable to create study guide.' and stop.\n"
            "Include these Markdown sections:\n"
            "- Title\n"
            "- Introduction\n"
            "- Learning Objectives\n"
            "- Key Concepts\n"
            "- Detailed Explanations\n"
            "- Practical / Code Examples (with proper indentation in fenced ```python blocks)\n"
            "- Important Points & Revision Notes\n"
            "- Summary\n"
            "- Source References (with page numbers)\n"
            f"Do NOT change the topic '{topic}' to anything else."
        ),
        expected_output="Structured Markdown study guide for the exact requested topic, or 'INSUFFICIENT_INFORMATION: ...'.",
        agent=writer,
        context=[research_task],
    )

    review_task = Task(
        description=(
            f"Review the Writer's study guide for the exact topic '{topic}' against the original excerpts below.\n"
            "Verify:\n"
            f"1. Topic relevance: Is the guide strictly about '{topic}'? NEVER change '{topic}' to another topic.\n"
            "2. Technical correctness, completeness, and explanation quality.\n"
            "3. Python code syntax and indentation.\n"
            "4. Citation accuracy and absence of unsupported claims.\n"
            f"If the guide is about a different topic, contains unsupported claims, or lacks sufficient source material, respond starting with 'INSUFFICIENT_INFORMATION:' and explain why.\n"
            "Otherwise, provide clear verification notes (strengths, any minor corrections applied) followed by the verified study guide.\n\n"
            f"Original Excerpts:\n{source_context}"
        ),
        expected_output="Verification notes and verified study guide, or 'INSUFFICIENT_INFORMATION: ...'.",
        agent=reviewer,
        context=[write_task],
    )

    crew = Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, write_task, review_task],
        process=Process.sequential,
        task_callback=_on_task_complete,
        verbose=False,
    )
    try:
        result = crew.kickoff()
    except Exception as exc:
        logger.error("CrewAI study guide execution failed: %s", exc)
        raise RuntimeError(
            "Unable to generate the study guide right now. Please check your API key or try again."
        ) from exc

    research_output = str(research_task.output) if research_task.output else ""
    writer_output = str(write_task.output) if write_task.output else ""
    review_output = str(result)

    if "INSUFFICIENT_INFORMATION" in review_output or "INSUFFICIENT_INFORMATION" in writer_output:
        return {
            "topic": topic,
            "sufficient": False,
            "research_notes": research_output,
            "study_guide": (
                f"Insufficient information in the uploaded documents to create a study guide for '{topic}'."
            ),
            "review": review_output,
            "citations": [],
        }

    return {
        "topic": topic,
        "sufficient": True,
        "research_notes": research_output,
        "study_guide": writer_output or review_output,
        "review": review_output,
        "citations": citations,
    }
