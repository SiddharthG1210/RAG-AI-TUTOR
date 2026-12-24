"""Tests for ``tutor.report``: the agreement, the grade table, and the whole report.

The database is in memory. ``make_db()`` fills it with the example agreed at
the start of M3 concept "Measuring the grader": 10 sampled grades (8 agreed),
3 corrections of your own, 4 flags and 40 asked questions. No LLM is
involved anywhere in this module.
"""

import sqlite3
from types import SimpleNamespace

import pytest

from tutor.db import (
    connect,
    list_passages,
    list_questions,
    mark_question_used,
    save_attempt,
    save_chapter,
    save_flag,
    save_mark,
    save_questions,
)
from tutor.grading import Grade
from tutor.ingest.pdf import Paragraph, Topic
from tutor.report import MIN_SAMPLED, Report, agreement, build_report, grade_table

PAIRS = [
    ("correct", "correct"),
    ("correct", "correct"),
    ("partly correct", "partly correct"),
    ("incorrect", "incorrect"),
    ("correct", "partly correct"),
    ("partly correct", "partly correct"),
    ("incorrect", "partly correct"),
    ("correct", "correct"),
    ("partly correct", "partly correct"),
    ("correct", "correct"),
]
"""The 10 sampled grades from the example, as (tutor's verdict, your verdict)."""

TABLE = {
    "correct": {"correct": 4, "partly correct": 1, "incorrect": 0},
    "partly correct": {"correct": 0, "partly correct": 3, "incorrect": 0},
    "incorrect": {"correct": 0, "partly correct": 1, "incorrect": 1},
}
"""The grade table those 10 pairs make: rows are the tutor's verdict, columns yours."""

FLAGS = {
    "Not answerable from the passage": 1,
    "Ambiguous": 2,
    "Incorrect": 0,
    "Messy formula or code": 1,
}
"""The example's flags by reason, as the report labels them."""


def make_db(pairs: list[tuple[str, str]], asked: int = 40) -> sqlite3.Connection:
    """Fill an in-memory database with the example: sampled grades, own corrections, flags.

    Args:
        pairs: The sampled grades to save, as (tutor's verdict, your verdict).
        asked: How many questions to write and mark used (at least
            ``len(pairs) + 3``: one question per attempt).

    Returns:
        The connection.
    """
    conn = connect(":memory:")
    topic = Topic("1.3.1.2", "Classification", 4, 49, "9")
    save_chapter(conn, [topic], {"1.3.1.2": [[Paragraph("1.3.1.2", 49, "9", "…", 49, "9")]]})
    passage_id = list_passages(conn)[0]["id"]
    written = [
        SimpleNamespace(question=f"Q{n}?", key_points=["a"], quote="…") for n in range(asked)
    ]
    save_questions(conn, passage_id, written, "v")
    questions = [row["id"] for row in list_questions(conn, passage_id)]
    for question_id in questions:
        mark_question_used(conn, question_id)

    def attempt(question_id: int, verdict: str) -> int:
        """Save one supported attempt with the tutor's verdict, and return its id."""
        grade = Grade(quotes=["…"], missing=[], wrong=[], extras=[], verdict=verdict)
        return save_attempt(conn, question_id, None, "a", "a", grade, True, "v", "m", "s")

    # The sampled grades: agreeing ones store no verdict of yours (None).
    for question_id, (tutor_verdict, your_verdict) in zip(questions, pairs, strict=False):
        yours = None if your_verdict == tutor_verdict else your_verdict
        save_mark(conn, attempt(question_id, tutor_verdict), yours, sampled=True)
    # 3 grades you corrected on your own, on the next 3 questions.
    for question_id in questions[len(pairs) : len(pairs) + 3]:
        save_mark(conn, attempt(question_id, "correct"), "incorrect")
    # 4 flags: 1 not answerable, 2 ambiguous, 1 messy formula/code.
    for question_id, reason in zip(
        questions, ["not_answerable", "ambiguous", "ambiguous", "messy_text"], strict=False
    ):
        save_flag(conn, question_id, reason, None)
    return conn


def test_agreement_is_the_share_of_matching_pairs() -> None:
    """8 of the 10 example pairs match: 0.8."""
    assert agreement(PAIRS) == 0.8


def test_agreement_with_no_pairs_fails_loudly() -> None:
    """0 out of 0 isn't a share: it raises instead of dividing by zero."""
    with pytest.raises(ValueError, match="No sampled grades"):
        agreement([])


def test_the_grade_table_counts_every_cell_zeros_included() -> None:
    """The example's 3×3 table; its diagonal (4 + 3 + 1) is the 8 agreements."""
    table = grade_table(PAIRS)
    assert table == TABLE
    assert sum(table[verdict][verdict] for verdict in table) == 8


def test_the_grade_table_refuses_something_that_isnt_a_verdict() -> None:
    """A typo in a pair fails loudly instead of growing a 4th row."""
    with pytest.raises(ValueError, match="isn't a pair of verdicts"):
        grade_table([("correct", "mostly right")])


def test_after_10_sampled_grades_the_report_shows_everything() -> None:
    """M3's "Done when": the agreement, the grade table and flags by reason, from the example."""
    report = build_report(make_db(PAIRS))
    assert report == Report(
        sampled=10,
        agreement=0.8,
        grade_table=TABLE,
        own_corrections=3,
        flags_by_reason=FLAGS,
        questions_asked=40,
        questions_flagged=4,
    )
    assert report.flagged_share == 0.1


def test_below_10_sampled_grades_the_agreement_and_table_wait() -> None:
    """3 sampled grades: no agreement or table yet; the counts and flags are there."""
    report = build_report(make_db(PAIRS[:3]))
    assert report.sampled == 3
    assert report.agreement is None
    assert report.grade_table is None
    assert report.own_corrections == 3
    assert report.flags_by_reason == FLAGS
    assert MIN_SAMPLED == 10


def test_an_empty_database_gives_an_empty_report() -> None:
    """Nothing studied yet: zeros everywhere, every flag reason at 0, and no share to show."""
    report = build_report(connect(":memory:"))
    assert report == Report(
        sampled=0,
        agreement=None,
        grade_table=None,
        own_corrections=0,
        flags_by_reason=dict.fromkeys(FLAGS, 0),
        questions_asked=0,
        questions_flagged=0,
    )
    assert report.flagged_share is None
