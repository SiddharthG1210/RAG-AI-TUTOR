"""Tests for ``tutor.mc``: the checks, the shuffle, and the chain from a passage to its MC pool.

No request ever reaches Groq: ``monkeypatch`` swaps the LLM call, the settings
and the prompt inside ``tutor.mc``, as ``tests/test_questions.py`` does. The
database is in memory, so ``data/tutor.db`` is never touched.
"""

import json
import random
import sqlite3
from types import SimpleNamespace
from typing import Any

import pytest

from tutor import mc
from tutor.db import (
    connect,
    get_attempt,
    list_passages,
    list_questions,
    next_unused_question,
    save_chapter,
    save_questions,
)
from tutor.ingest.pdf import Paragraph, Topic
from tutor.llm import Prompt, strict_schema
from tutor.mc import (
    CANT_STAND_ALONE,
    MCQuestion,
    MCQuestionSet,
    WrongOption,
    grade_pick,
    options_are_usable,
    shuffle_options,
    type_for_turn,
    write_mc_questions,
)
from tutor.questions import Question

PASSAGE_TEXT = (
    "It can be difficult to optimize a model that can only output a firm categorical "
    "assignment. In these cases, it is usually much easier to express our model in the "
    "language of probabilities."
)
REAL_QUOTE = (
    "In these cases, it is usually much easier to express our model in the language of "
    "probabilities."
)


def an_mc_question(
    text: str = "Why use probabilities?",
    quote: str = REAL_QUOTE,
    answer: str = "They are easier to optimize",
    wrong: tuple[str, str, str] = ("They need no data", "They are never wrong", "They are firm"),
) -> MCQuestion:
    """Build a question as the LLM would write it; every argument has a usable default.

    Args:
        text: The question.
        quote: The quote it's based on.
        answer: The right answer.
        wrong: The 3 wrong options; each one's reason is "Not: <option>".

    Returns:
        The question.
    """
    options = [WrongOption(text=option, why_wrong=f"Not: {option}") for option in wrong]
    return MCQuestion(quote=quote, question=text, answer=answer, wrong_options=options)


@pytest.fixture
def conn() -> sqlite3.Connection:
    """An in-memory database holding one passage."""
    conn = connect(":memory:")
    topic = Topic("1.3.1.2", "Classification", 4, 49, "9")
    save_chapter(
        conn, [topic], {"1.3.1.2": [[Paragraph("1.3.1.2", 49, "9", PASSAGE_TEXT, 49, "9")]]}
    )
    return conn


def use(monkeypatch: pytest.MonkeyPatch, questions: list[MCQuestion]) -> list[dict[str, Any]]:
    """Swap the LLM call, the settings and the prompt inside ``tutor.mc``.

    Args:
        monkeypatch: pytest's fixture.
        questions: The 3 questions every fake call returns.

    Returns:
        A list that gains one dict per call, holding what the call was sent.
    """
    calls: list[dict[str, Any]] = []

    def fake(conn: sqlite3.Connection, messages: list, schema: type, **kwargs: Any) -> Any:
        """Record the call and return the fixed questions."""
        calls.append({"messages": messages, "schema": schema, **kwargs})
        return MCQuestionSet(questions=questions)

    monkeypatch.setattr(mc, "complete_structured", fake)
    monkeypatch.setattr(mc, "get_settings", lambda: SimpleNamespace(question_model="fake/model"))
    monkeypatch.setattr(mc, "load_prompt", lambda name: Prompt(f"The {name} prompt.", "abc123"))
    return calls


@pytest.mark.parametrize(
    ("wrong", "usable"),
    [
        (("They need no data", "They are never wrong", "They are firm"), True),
        # The same as the answer, apart from capitals and spaces.
        (("they are  EASIER to optimize", "They are never wrong", "They are firm"), False),
        # Two wrong options the same.
        (("They are firm", "They are firm", "They are never wrong"), False),
        (("  ", "They are never wrong", "They are firm"), False),
        (("All of the above", "They are never wrong", "They are firm"), False),
        (("The passage doesn't say", "They are never wrong", "They are firm"), False),
    ],
)
def test_options_are_usable(wrong: tuple[str, str, str], usable: bool) -> None:
    """Repeated, empty, self-referring and passage-mentioning options are refused."""
    assert options_are_usable(an_mc_question(wrong=wrong)) is usable


@pytest.mark.parametrize(
    ("question", "stands_alone"),
    [
        # Two real questions from the first run of the prompt.
        (
            "Which of the following self-supervised tasks is NOT mentioned for image data?",
            False,
        ),
        ("What is the primary goal of the fields that study causality as described?", False),
        ("Which one of these needs labels?", False),
        # An ordinary "not", and "which" without a list to choose from.
        ("Why might a single GPU not be enough?", True),
        ("Which noise does squared error loss assume?", True),
    ],
)
def test_a_question_must_stand_on_its_own(question: str, stands_alone: bool) -> None:
    """A question that needs its options, or words you can't see, is caught."""
    assert (CANT_STAND_ALONE.search(question) is None) is stands_alone


def test_the_shuffle_keeps_track_of_the_right_option() -> None:
    """Wherever the answer lands, correct_option points at it, and it reaches all 4 places."""
    rng = random.Random(7)
    places = set()
    for _ in range(100):
        shuffled = shuffle_options(an_mc_question(), rng)
        right = shuffled.options[shuffled.correct_option]
        assert (right.text, right.why_wrong) == ("They are easier to optimize", None)
        # Every other option kept its own reason.
        others = [o for o in shuffled.options if o is not right]
        assert [o.why_wrong for o in others] == [f"Not: {o.text}" for o in others]
        assert len(shuffled.options) == 4
        places.add(shuffled.correct_option)
    assert places == {0, 1, 2, 3}


def test_only_questions_that_pass_every_check_are_saved(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A made-up quote and a question that needs its options are dropped; the wording is cut."""
    use(
        monkeypatch,
        [
            an_mc_question("According to the passage, why use probabilities?"),
            an_mc_question("Made up?", quote="Models never need data."),
            an_mc_question("Which of these is right?"),
        ],
    )
    passage = list_passages(conn)[0]

    [kept] = write_mc_questions(conn, passage, random.Random(7))

    assert kept.question == "Why use probabilities?"
    [row] = list_questions(conn, passage["id"])
    assert (row["type"], row["text"], row["quote"]) == ("mc", "Why use probabilities?", REAL_QUOTE)
    assert (row["prompt_version"], row["used"]) == ("abc123", 0)
    options = json.loads(row["options"])
    assert options == [option.model_dump() for option in kept.options]
    assert options[row["correct_option"]] == {
        "text": "They are easier to optimize",
        "why_wrong": None,
    }


def test_the_call_sends_the_prompt_the_passage_and_every_earlier_question(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Earlier typed questions are listed too, so an MC question doesn't give one away."""
    calls = use(monkeypatch, [an_mc_question()] * 3)
    passage = list_passages(conn)[0]
    typed = Question(question="What is hard?", key_points=["a point"], quote=REAL_QUOTE)
    save_questions(conn, passage["id"], [typed], "v")

    write_mc_questions(conn, passage)

    [call] = calls
    assert call["messages"] == [
        {"role": "system", "content": "The mc_writer prompt."},
        {
            "role": "user",
            "content": f"Passage:\n{PASSAGE_TEXT}\n\n"
            "Questions already written for this passage:\n- What is hard?",
        },
    ]
    assert call["schema"] is MCQuestionSet
    assert (call["model"], call["purpose"]) == ("fake/model", "mc_questions")


def test_a_question_the_passage_already_has_is_dropped(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same words as an earlier typed question: you'd be asked it a second time."""
    use(monkeypatch, [an_mc_question("Why use probabilities?")] * 3)
    passage = list_passages(conn)[0]
    typed = Question(question="Why use probabilities?", key_points=["a point"], quote=REAL_QUOTE)
    save_questions(conn, passage["id"], [typed], "v")

    assert write_mc_questions(conn, passage) == []


def test_each_type_has_its_own_pool(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a type, next_unused_question() never hands out an MC question."""
    use(monkeypatch, [an_mc_question()] * 3)
    passage = list_passages(conn)[0]
    write_mc_questions(conn, passage)
    assert next_unused_question(conn, passage["id"]) is None
    assert next_unused_question(conn, passage["id"], "mc")["type"] == "mc"

    typed = Question(question="What is hard?", key_points=["a point"], quote=REAL_QUOTE)
    save_questions(conn, passage["id"], [typed], "v")
    assert next_unused_question(conn, passage["id"])["text"] == "What is hard?"


def test_the_schema_asks_for_the_quote_first() -> None:
    """The LLM writes the fields in the schema's order, so the evidence must come first."""
    schema = strict_schema(MCQuestionSet)
    assert schema["$defs"]["MCQuestion"]["required"] == [
        "quote",
        "question",
        "answer",
        "wrong_options",
    ]


def a_saved_mc_question(conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch) -> sqlite3.Row:
    """Write a pool with the fake LLM and return its first question's row.

    Args:
        conn: The database.
        monkeypatch: pytest's fixture.

    Returns:
        The row, with ``type`` ``'mc'``.
    """
    use(monkeypatch, [an_mc_question()] * 3)
    passage = list_passages(conn)[0]
    write_mc_questions(conn, passage)
    return next_unused_question(conn, passage["id"], "mc")


def test_every_pick_is_graded_and_saved_without_an_llm_call(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The right option is correct, the other 3 are incorrect with their own reason."""
    question = a_saved_mc_question(conn, monkeypatch)
    # From here on, any LLM call fails the test.
    monkeypatch.setattr(mc, "complete_structured", lambda *_, **__: pytest.fail("no LLM call"))

    for pick, option in enumerate(json.loads(question["options"])):
        result = grade_pick(conn, question, pick, "s1")
        is_right = pick == question["correct_option"]
        assert result.final_verdict == ("correct" if is_right else "incorrect")
        assert result.grade.wrong == ([] if is_right else [option["why_wrong"]])
        assert result.grade.quotes == [REAL_QUOTE]
        assert (result.supported, result.reused) == (True, False)
        saved = get_attempt(conn, result.attempt_id)
        assert (saved["answer"], saved["session_id"]) == (option["text"], "s1")
        assert (saved["verdict"], saved["model"]) == (result.grade.verdict, "code")


@pytest.mark.parametrize("pick", [-1, 4])
def test_a_pick_that_isnt_an_option_fails_loudly(
    pick: int, conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python would read options[-1] as the last option, so the range is checked first."""
    question = a_saved_mc_question(conn, monkeypatch)
    with pytest.raises(ValueError, match="isn't an option"):
        grade_pick(conn, question, pick)


def test_a_typed_question_cant_be_graded_as_a_pick(conn: sqlite3.Connection) -> None:
    """A typed question has no options to pick from."""
    passage_id = list_passages(conn)[0]["id"]
    typed = Question(question="What is hard?", key_points=["a point"], quote=REAL_QUOTE)
    save_questions(conn, passage_id, [typed], "v")
    with pytest.raises(ValueError, match="isn't multiple choice"):
        grade_pick(conn, next_unused_question(conn, passage_id), 0)


def test_a_mixed_session_asks_multiple_choice_every_third_question() -> None:
    """Typed, typed, mc, and round again; the other two session types never change."""
    assert [type_for_turn("mixed", answered) for answered in range(6)] == [
        "typed",
        "typed",
        "mc",
        "typed",
        "typed",
        "mc",
    ]
    assert {type_for_turn("typed", n) for n in range(6)} == {"typed"}
    assert {type_for_turn("mc", n) for n in range(6)} == {"mc"}
    with pytest.raises(ValueError, match="isn't an answer type"):
        type_for_turn("essay", 0)


def test_a_question_with_unusable_options_is_dropped(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing kept, nothing is saved: the study loop decides what comes next."""
    use(monkeypatch, [an_mc_question(wrong=("None of the above", "No", "Never"))] * 3)
    passage = list_passages(conn)[0]
    assert write_mc_questions(conn, passage) == []
    assert list_questions(conn, passage["id"]) == []
