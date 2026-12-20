"""Quiz generation and Pydantic validation module for StudyMate."""

from pydantic import BaseModel, Field, field_validator
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

import config
from document import search_documents
from qa import validate_topic_relevance

logger = config.get_logger("studymate.quiz")


class QuizQuestion(BaseModel):
    """Schema for a single multiple-choice quiz question."""

    question: str = Field(..., description="The multiple-choice question text.")
    options: list[str] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Exactly four distinct, meaningful answer choices.",
    )
    correct_answer: str = Field(
        ..., description="The exact text of the correct option."
    )
    explanation: str = Field(
        ..., description="Short explanation grounded in the source text."
    )
    page_reference: str = Field(
        default="Unknown",
        description="Source page reference, e.g. 'Page 12'.",
    )

    @field_validator("options")
    @classmethod
    def check_distinct_options(cls, options: list[str]) -> list[str]:
        cleaned = [opt.strip() for opt in options if opt and opt.strip()]
        if len(cleaned) != 4 or len(set(cleaned)) != 4:
            raise ValueError("Each question must have 4 distinct, non-empty options.")
        return cleaned

    @field_validator("correct_answer")
    @classmethod
    def check_correct_answer_in_options(cls, value: str, info) -> str:
        options = info.data.get("options", [])
        if options and value.strip() not in options:
            raise ValueError("correct_answer must match one of the four options.")
        return value.strip()


class Quiz(BaseModel):
    """Schema for a generated multiple-choice quiz."""

    topic: str = Field(..., description="Topic or chapter covered by the quiz.")
    questions: list[QuizQuestion] = Field(..., min_length=1)


QUIZ_PROMPT = """You are an academic quiz creator for exam preparation.
Create EXACTLY {num_questions} {difficulty}-difficulty ({question_type}) multiple-choice questions strictly about "{topic}" using ONLY the verified study material below.

Rules:
- Generate exactly {num_questions} unique questions (no duplicate or nearly identical questions).
- Match the requested style ({question_type}) and difficulty ({difficulty}):
  * conceptual: test core definitions, rules, and principles.
  * scenario-based: present a short practical or code scenario and ask what happens or why.
  * application-based: ask how to apply a concept or choose the right code/approach.
  * mixed: combine conceptual, scenario-based, and application-based questions.
- Every question must directly test concepts from "{topic}" supported by the study material.
- Do NOT substitute another topic.
- Do NOT generate questions from bibliography entries, URLs, or publication years.
- Each question must have exactly 4 distinct, meaningful answer options.
- `correct_answer` must exactly match one of the 4 options.
- `explanation` must clearly explain why the answer is correct based on the text.
- `page_reference` must cite the page number from the excerpt (e.g., "Page 12").

Study Material:
{context}"""


def validate_quiz(
    quiz_data: Quiz | dict | str,
    expected_count: int | None = None,
) -> Quiz:
    """Validate quiz data against the Pydantic Quiz schema, uniqueness, and question count."""
    if isinstance(quiz_data, Quiz):
        quiz = Quiz.model_validate(quiz_data.model_dump())
    elif isinstance(quiz_data, str):
        quiz = Quiz.model_validate_json(quiz_data)
    elif isinstance(quiz_data, dict):
        quiz = Quiz.model_validate(quiz_data)
    else:
        raise TypeError(f"Unsupported quiz data type: {type(quiz_data)}")

    if expected_count is not None and len(quiz.questions) != expected_count:
        raise ValueError(
            f"Expected {expected_count} questions, but generated {len(quiz.questions)}."
        )

    seen_questions: set[str] = set()
    for q in quiz.questions:
        normalized = q.question.strip().lower()
        if normalized in seen_questions:
            raise ValueError("Generated quiz contained duplicate questions.")
        seen_questions.add(normalized)

    return quiz


@traceable(name="generate_quiz")
def generate_quiz(
    topic: str,
    num_questions: int = 5,
    llm=None,
    persist_directory: str | None = None,
    source_filter: str | None = None,
    difficulty: str = "medium",
    question_type: str = "mixed",
) -> Quiz:
    """Generate and validate a topic-grounded multiple-choice quiz."""
    if not topic.strip():
        raise ValueError("Please provide a topic or chapter for the quiz.")

    docs = search_documents(
        query=topic,
        k=20,
        persist_directory=persist_directory,
        source_filter=source_filter,
    )
    model = llm if llm is not None else config.get_llm(temperature=0.2)

    is_sufficient, relevant_docs, reason = validate_topic_relevance(
        query=topic, documents=docs, llm=model
    )
    if not is_sufficient:
        raise ValueError(
            f"Insufficient information in the uploaded documents to generate a quiz on '{topic}'. {reason}"
        )

    context_text = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'PDF')}, Page {d.metadata.get('page_number', '?')}]\n{d.page_content}"
        for d in relevant_docs
    )

    prompt = ChatPromptTemplate.from_messages([("human", QUIZ_PROMPT)])
    messages = prompt.format_messages(
        num_questions=num_questions,
        difficulty=difficulty,
        question_type=question_type,
        topic=topic,
        context=context_text,
    )

    try:
        structured_llm = model.with_structured_output(Quiz)
        raw_quiz = structured_llm.invoke(messages)
    except Exception as exc:
        logger.error("Quiz generation error: %s", exc)
        raise RuntimeError(
            "Unable to generate the quiz right now. Please try again or reduce the question count."
        ) from exc

    return validate_quiz(raw_quiz, expected_count=num_questions)
