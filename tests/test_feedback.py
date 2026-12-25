"""Tests for ``tutor.feedback``: the grade picker's choices, saving your grade, and flagging.

The database is in memory, with one passage, one question and one attempt
the tutor graded "partly correct". No LLM is involved anywhere in this module.
"""

import sqlite3
from types import SimpleNamespace

import pytest

from tutor.db import (
    connect,
    get_flag,
    get_mark,
    list_passages,
    list_questions,
    save_attempt,
    save_chapter,
    save_mc_questions,
    save_questions,
    supported_attempt_number,
)
from tutor.feedback import (
    FLAG_REASONS,
    VERDICTS,
    correct_grade,
    flag_question,
    grade_choices,
    is_sampled,
    sample_choices,
)
from tutor.grading import Grade, GradedAnswer
from tutor.ingest.pdf import Paragraph, Topic
from tutor.mc import Option, PoolQuestion, grade_pick

GRADE = Grade(quotes=["much easier"], missing=[], wrong=[], extras=[], verdict="partly correct")


def one_attempt(supported: bool = True) -> tuple[sqlite3.Connection, int, int]:
    """Make an in-memory database with one question and one graded attempt at it.

    Args:
        supported: Whether the attempt's quotes checked out.

    Returns:
        The connection, the question's id and the attempt's id.
    """
    conn = connect(":memory:")
    topic = Topic("1.3.1.2", "Classification", 4, 49, "9")
    save_chapter(conn, [topic], {"1.3.1.2": [[Paragraph("1.3.1.2", 49, "9", "…", 49, "9")]]})
    passage_id = list_passages(conn)[0]["id"]
    question = SimpleNamespace(question="Why?", key_points=["a point"], quote="…")
    save_questions(conn, passage_id, [question], "v")
    question_id = list_questions(conn, passage_id)[0]["id"]
    attempt_id = save_attempt(conn, question_id, None, "a", "a", GRADE, supported, "v", "m", "s")
    return conn, question_id, attempt_id


def test_the_verdicts_come_from_the_grade_form() -> None:
    """One list of verdicts, read from the type Grade uses."""
    assert VERDICTS == ("correct", "partly correct", "incorrect")


@pytest.mark.parametrize(
    ("tutor", "yours", "expected"),
    [
        ("partly correct", None, ["correct", "incorrect"]),
        ("partly correct", "correct", ["partly correct", "incorrect"]),
        (None, None, ["correct", "partly correct", "incorrect"]),
        (None, "incorrect", ["correct", "partly correct"]),
    ],
    ids=["tutor's grade", "after yours", "no support", "no support, after yours"],
)
def test_the_picker_offers_every_verdict_but_the_one_in_force(
    tutor: str | None, yours: str | None, expected: list[str]
) -> None:
    """Yours wins over the tutor's; with neither, all three are offered."""
    assert grade_choices(tutor, yours) == expected


def test_a_different_grade_is_saved_as_yours() -> None:
    """Grade is wrong → correct: a disagreeing mark holding your verdict."""
    conn, _question_id, attempt_id = one_attempt()
    assert correct_grade(conn, attempt_id, "correct") == "correct"
    mark = get_mark(conn, attempt_id)
    assert (mark["agrees"], mark["your_verdict"], mark["sampled"]) == (0, "correct", 0)


def test_picking_the_tutors_grade_again_means_you_agree() -> None:
    """Taking a correction back: the mark agrees, and there's no verdict of yours."""
    conn, _question_id, attempt_id = one_attempt()
    correct_grade(conn, attempt_id, "correct")
    assert correct_grade(conn, attempt_id, "partly correct") is None
    mark = get_mark(conn, attempt_id)
    assert (mark["agrees"], mark["your_verdict"]) == (1, None)


def test_on_an_unsupported_grade_any_verdict_is_yours() -> None:
    """The tutor's grade was never shown, so even its own verdict counts as yours."""
    conn, _question_id, attempt_id = one_attempt(supported=False)
    assert correct_grade(conn, attempt_id, "partly correct") == "partly correct"


def test_a_verdict_that_isnt_one_of_the_three_fails_loudly() -> None:
    """A typo never reaches the database."""
    conn, _question_id, attempt_id = one_attempt()
    with pytest.raises(ValueError, match="isn't a verdict"):
        correct_grade(conn, attempt_id, "mostly right")
    assert get_mark(conn, attempt_id) is None


def test_there_are_four_flag_reasons_with_labels() -> None:
    """PLAN.md's 4 reasons, in order."""
    assert list(FLAG_REASONS) == ["not_answerable", "ambiguous", "incorrect", "messy_text"]


@pytest.mark.parametrize(("note", "saved"), [("  two readings ", "two readings"), ("   ", None)])
def test_a_flag_is_saved_with_its_note_trimmed(note: str, saved: str | None) -> None:
    """Spaces around the note go; a blank note is saved as no note."""
    conn, question_id, _attempt_id = one_attempt()
    flag_question(conn, question_id, "ambiguous", note)
    flag = get_flag(conn, question_id)
    assert (flag["reason"], flag["note"]) == ("ambiguous", saved)


def test_a_reason_that_isnt_one_of_the_four_fails_loudly() -> None:
    """Only the 4 reasons are saved."""
    conn, question_id, _attempt_id = one_attempt()
    with pytest.raises(ValueError, match="isn't a flag reason"):
        flag_question(conn, question_id, "boring", None)
    assert get_flag(conn, question_id) is None


# --- The fixed sample (M3 concept "Measuring the grader") ------------------------------


def more_attempts(
    conn: sqlite3.Connection, question_id: int, supported: list[bool]
) -> list[GradedAnswer]:
    """Save more attempts at the question, and the GradedAnswer each would hand back.

    Args:
        conn: The database from ``one_attempt()``.
        question_id: Its question.
        supported: Whether each new attempt's quotes checked out, in order.

    Returns:
        One fresh (not reused) ``GradedAnswer`` per new attempt.
    """
    results = []
    for number, ok in enumerate(supported):
        answer = f"answer {number}"
        attempt_id = save_attempt(conn, question_id, None, answer, answer, GRADE, ok, "v", "m", "s")
        results.append(GradedAnswer(attempt_id, GRADE, supported=ok, reused=False))
    return results


def test_every_4th_supported_grade_is_sampled() -> None:
    """one_attempt() saved the 1st; of the next 7, the 4th and 8th supported grades are sampled."""
    conn, question_id, _attempt_id = one_attempt()
    results = more_attempts(conn, question_id, [True] * 7)
    # results[0] is the 2nd supported attempt, so results[2] is the 4th.
    assert [is_sampled(conn, result) for result in results] == [
        False,
        False,
        True,
        False,
        False,
        False,
        True,
    ]


def test_an_unsupported_grade_is_never_sampled_and_isnt_counted() -> None:
    """2nd, 3rd, then an unsupported one (not sampled, not counted), then the 4th: sampled."""
    conn, question_id, _attempt_id = one_attempt()
    results = more_attempts(conn, question_id, [True, True, False, True])
    assert [is_sampled(conn, result) for result in results] == [False, False, False, True]


def test_a_reused_grade_is_never_sampled() -> None:
    """The 4th supported attempt, shown again for a repeated answer: not asked a second time."""
    conn, question_id, _attempt_id = one_attempt()
    fourth = more_attempts(conn, question_id, [True, True, True])[-1]
    assert is_sampled(conn, fourth)
    reused = GradedAnswer(fourth.attempt_id, GRADE, supported=True, reused=True)
    assert not is_sampled(conn, reused)


def test_the_samples_choices_say_yes_on_the_tutors_verdict() -> None:
    """One choice per verdict, in order; the tutor's own one means you agree."""
    assert sample_choices("partly correct") == [
        ("No: it's correct", "correct"),
        ("Yes: partly correct is right", "partly correct"),
        ("No: it's incorrect", "incorrect"),
    ]


@pytest.mark.parametrize(
    ("verdict", "agrees", "yours"),
    [("partly correct", 1, None), ("incorrect", 0, "incorrect")],
    ids=["yes", "no"],
)
def test_an_answer_to_the_sample_is_saved_as_sampled(
    verdict: str, agrees: int, yours: str | None
) -> None:
    """Yes → an agreeing sampled mark; No → your verdict, sampled."""
    conn, _question_id, attempt_id = one_attempt()
    correct_grade(conn, attempt_id, verdict, sampled=True)
    mark = get_mark(conn, attempt_id)
    assert (mark["agrees"], mark["your_verdict"], mark["sampled"]) == (agrees, yours, 1)


# --- Multiple choice (M3 concept "Multiple-choice questions") ---------------------------


def a_pick(conn: sqlite3.Connection) -> GradedAnswer:
    """Save a multiple-choice question on the one passage, and answer it wrongly.

    Args:
        conn: A database from ``one_attempt()``.

    Returns:
        The graded pick.
    """
    passage_id = list_passages(conn)[0]["id"]
    options = [Option(text="right", why_wrong=None)]
    options += [Option(text=f"wrong {n}", why_wrong="because") for n in (1, 2, 3)]
    save_mc_questions(conn, passage_id, [PoolQuestion("Which?", options, 0, "…")], "v")
    return grade_pick(conn, list_questions(conn, passage_id)[-1], 1)


def test_multiple_choice_grades_are_never_sampled_or_counted() -> None:
    """Picks between typed answers don't shift which typed grade is the 4th."""
    conn, question_id, _attempt_id = one_attempt()  # the 1st typed grade
    picks = [a_pick(conn) for _ in range(4)]
    assert not any(is_sampled(conn, pick) for pick in picks)
    typed = more_attempts(conn, question_id, [True, True, True])  # the 2nd, 3rd and 4th
    assert [is_sampled(conn, result) for result in typed] == [False, False, True]
    with pytest.raises(ValueError, match="multiple choice"):
        supported_attempt_number(conn, picks[0].attempt_id)


def test_a_multiple_choice_grade_cant_be_corrected_but_its_question_can_be_flagged() -> None:
    """There's no LLM judgement to correct; a wrong stored answer means a bad question."""
    conn, _question_id, _attempt_id = one_attempt()
    pick = a_pick(conn)
    with pytest.raises(ValueError, match="flag the question"):
        correct_grade(conn, pick.attempt_id, "correct")
    assert get_mark(conn, pick.attempt_id) is None
    question_id = list_questions(conn, list_passages(conn)[0]["id"])[-1]["id"]
    flag_question(conn, question_id, "incorrect", None)
    assert get_flag(conn, question_id)["reason"] == "incorrect"
