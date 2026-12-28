"""Tests for ``tutor.scheduling``: final grade → rating → updated card → saved.

The clock is fake: every function takes ``now`` as an argument, so a test
passes a fixed date and moves it forward by hand instead of waiting for days.
The database is in memory, and no LLM is called: the grades are written here.

FSRS shifts gaps of 3 days or more by a small random amount, so those tests
compare gaps ("longer than before") instead of expecting an exact date. The
first gaps (1 or 2 days) are never shifted.
"""

import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fsrs import Card, Rating

from tutor.db import (
    connect,
    get_card,
    list_passages,
    list_questions,
    list_reviews,
    save_attempt,
    save_chapter,
    save_flag,
    save_questions,
)
from tutor.grading import Grade, GradedAnswer
from tutor.ingest.pdf import Paragraph, Topic
from tutor.scheduling import load_card, pick_rating, schedule_passage, update_card

NOW = datetime(2026, 12, 27, 13, 0, tzinfo=UTC)


# --- link 1: pick_rating() -------------------------------------------------------------


@pytest.mark.parametrize(
    ("verdict", "question_type", "rating"),
    [
        ("correct", "typed", Rating.Good),
        ("partly correct", "typed", Rating.Hard),
        ("incorrect", "typed", Rating.Again),
        ("correct", "mc", Rating.Hard),
        ("incorrect", "mc", Rating.Again),
    ],
)
def test_pick_rating_follows_the_grade_and_the_question_type(
    verdict: str, question_type: str, rating: Rating
) -> None:
    """Each grade gets the rating PLAN.md gives it, and a right MC pick counts for less."""
    assert pick_rating(verdict, question_type, flagged=False) == rating


@pytest.mark.parametrize("question_type", ["typed", "mc"])
@pytest.mark.parametrize("verdict", ["correct", "incorrect"])
def test_pick_rating_gives_none_for_a_flagged_question(verdict: str, question_type: str) -> None:
    """A flagged question says nothing about your memory, whatever the grade."""
    assert pick_rating(verdict, question_type, flagged=True) is None


def test_pick_rating_gives_none_without_a_grade() -> None:
    """No supported grade and none of yours: there's nothing to tell FSRS."""
    assert pick_rating(None, "typed", flagged=False) is None


def test_pick_rating_refuses_a_misspelled_verdict() -> None:
    """An unknown verdict raises, instead of quietly counting as a good answer."""
    with pytest.raises(ValueError, match="'almost' isn't a verdict"):
        pick_rating("almost", "typed", flagged=False)


# --- link 2: update_card() -------------------------------------------------------------


def test_update_card_schedules_a_good_answer_days_ahead_and_a_forgotten_one_sooner() -> None:
    """From the same new card, Good gives 2 days and Again gives 1."""
    new = Card(card_id=1, due=NOW)
    good = update_card(new, Rating.Good, NOW)
    again = update_card(new, Rating.Again, NOW)
    assert good.due == NOW + timedelta(days=2)
    assert again.due == NOW + timedelta(days=1)
    # The card passed in isn't changed.
    assert new.due == NOW and new.last_review is None


def test_update_card_makes_the_gap_grow_each_time_you_remember() -> None:
    """Good again on the due date gives a longer gap than the first one."""
    first = update_card(Card(card_id=1, due=NOW), Rating.Good, NOW)
    second = update_card(first, Rating.Good, first.due)
    assert second.due - first.due > first.due - NOW


# --- link 3: schedule_passage() --------------------------------------------------------


def a_turn(
    conn: sqlite3.Connection,
    verdict: str = "correct",
    your_verdict: str | None = None,
    supported: bool = True,
    question_type: str = "typed",
) -> tuple[int, int, GradedAnswer]:
    """Save one more question and answer on the same passage, as a finished turn leaves them.

    Args:
        conn: An in-memory database; the passage is saved on the first call.
        verdict: The tutor's verdict on the answer.
        your_verdict: Your correction, or ``None``.
        supported: Whether the tutor's quotes checked out.
        question_type: ``"typed"`` or ``"mc"``.

    Returns:
        ``(passage_id, question_id, result)``: what ``schedule_passage()`` takes.
    """
    if not list_passages(conn):
        topic = Topic("1.3.1.2", "Classification", 4, 49, "9")
        paragraph = Paragraph("1.3.1.2", 49, "9", "In classification, …", 49, "9")
        save_chapter(conn, [topic], {"1.3.1.2": [[paragraph]]})
    passage_id = list_passages(conn)[0]["id"]
    question = SimpleNamespace(question="Why?", key_points=["a point"], quote="In classification")
    save_questions(conn, passage_id, [question], "q-version")
    question_id = list_questions(conn, passage_id)[-1]["id"]
    # A real MC question also has options, but only its type matters here.
    conn.execute("UPDATE questions SET type = ? WHERE id = ?", (question_type, question_id))
    grade = Grade(quotes=[], missing=[], wrong=[], extras=[], verdict=verdict)
    attempt_id = save_attempt(
        conn, question_id, "s1", "An answer", "an answer", grade, supported, "v1", "m", "s"
    )
    result = GradedAnswer(attempt_id, grade, supported, reused=False, your_verdict=your_verdict)
    return passage_id, question_id, result


def test_schedule_passage_saves_the_card_and_logs_the_rating() -> None:
    """A first study ends with one card, due in 2 days, and one line in the log."""
    conn = connect(":memory:")
    passage_id, question_id, result = a_turn(conn, "correct")
    card = schedule_passage(conn, passage_id, question_id, result, NOW)
    assert card.due == NOW + timedelta(days=2)
    assert load_card(conn, passage_id, NOW).due == card.due  # what was saved
    [review] = list_reviews(conn, passage_id)
    assert (review["rating"], review["attempt_id"]) == ("Good", result.attempt_id)


def test_schedule_passage_brings_a_wrong_answer_back_sooner() -> None:
    """The same first study, graded incorrect, comes back a day earlier."""
    conn = connect(":memory:")
    card = schedule_passage(conn, *a_turn(conn, "incorrect"), NOW)
    assert card.due == NOW + timedelta(days=1)


def test_schedule_passage_uses_your_corrected_grade() -> None:
    """The tutor said incorrect, you said partly correct: FSRS is told Hard, not Again."""
    conn = connect(":memory:")
    passage_id, question_id, result = a_turn(conn, "incorrect", your_verdict="partly correct")
    schedule_passage(conn, passage_id, question_id, result, NOW)
    assert [r["rating"] for r in list_reviews(conn, passage_id)] == ["Hard"]


def test_schedule_passage_counts_a_right_multiple_choice_pick_as_hard() -> None:
    """The question's type reaches pick_rating()."""
    conn = connect(":memory:")
    passage_id, question_id, result = a_turn(conn, "correct", question_type="mc")
    schedule_passage(conn, passage_id, question_id, result, NOW)
    assert [r["rating"] for r in list_reviews(conn, passage_id)] == ["Hard"]


def test_schedule_passage_builds_on_the_saved_card_at_the_next_review() -> None:
    """A second right answer, on the due date, continues from the saved card."""
    conn = connect(":memory:")
    first = schedule_passage(conn, *a_turn(conn, "correct"), NOW)
    second = schedule_passage(conn, *a_turn(conn, "correct"), first.due)
    assert second.due - first.due > first.due - NOW


@pytest.mark.parametrize("question_type", ["typed", "mc"])
def test_schedule_passage_leaves_a_flagged_first_study_due_now(question_type: str) -> None:
    """No rating, but the new card is still saved, so the passage isn't lost."""
    conn = connect(":memory:")
    passage_id, question_id, result = a_turn(conn, "incorrect", question_type=question_type)
    save_flag(conn, question_id, "ambiguous", None)
    schedule_passage(conn, passage_id, question_id, result, NOW)
    assert get_card(conn, passage_id)["due"] == "2026-12-27T13:00:00+00:00"
    assert list_reviews(conn, passage_id) == []


def test_schedule_passage_leaves_the_card_alone_when_a_review_is_flagged() -> None:
    """On a review, a flagged question changes neither the due date nor the log."""
    conn = connect(":memory:")
    first = schedule_passage(conn, *a_turn(conn, "correct"), NOW)
    passage_id, question_id, result = a_turn(conn, "incorrect")
    save_flag(conn, question_id, "ambiguous", None)
    after = schedule_passage(conn, passage_id, question_id, result, first.due)
    assert after == first
    assert len(list_reviews(conn, passage_id)) == 1


def test_schedule_passage_without_a_grade_saves_only_a_new_card() -> None:
    """A grade without support, and none of yours: the new card is due now, nothing is logged."""
    conn = connect(":memory:")
    passage_id, question_id, result = a_turn(conn, "incorrect", supported=False)
    card = schedule_passage(conn, passage_id, question_id, result, NOW)
    assert card.due == NOW
    assert list_reviews(conn, passage_id) == []
