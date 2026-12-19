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
    save_questions,
)
from tutor.feedback import FLAG_REASONS, VERDICTS, correct_grade, flag_question, grade_choices
from tutor.grading import Grade
from tutor.ingest.pdf import Paragraph, Topic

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
