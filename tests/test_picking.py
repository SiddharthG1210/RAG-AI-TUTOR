"""Tests for ``tutor.picking``: which passage each button gives, and the number on it.

The clock is fake: every function takes ``now``, and ``study()`` writes the
fake date into the saved answer too, because SQLite would stamp it with the
real one. The database is in memory, and no LLM is called.

``tests/test_build.py`` checks the same rules through whole study sessions,
random clicks included.
"""

import sqlite3
from datetime import UTC, datetime, timedelta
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
    save_questions,
    save_skip,
)
from tutor.grading import Grade
from tutor.ingest.pdf import Paragraph, Topic
from tutor.picking import (
    ALTERNATE_ABOVE,
    asked_today,
    count_choices,
    counts_at_start,
    next_review_day,
    pick_new,
    pick_review,
    question_label,
    waiting_reviews,
)
from tutor.scheduling import schedule_answer, study_day

NOW = datetime(2027, 1, 20, 12, tzinfo=UTC)
DAY = timedelta(days=1)


def passages(count: int) -> tuple[sqlite3.Connection, list[int]]:
    """Make an in-memory database with some passages of 1.3.1.2 Classification.

    Args:
        count: How many passages.

    Returns:
        The connection, and the passages' ids in book order.
    """
    conn = connect(":memory:")
    topic = Topic("1.3.1.2", "Classification", 4, 49, "9")
    paragraphs = [
        [Paragraph("1.3.1.2", 49, "9", f"In classification, … ({n})", 49, "9")]
        for n in range(count)
    ]
    save_chapter(conn, [topic], {"1.3.1.2": paragraphs})
    return conn, [row["id"] for row in list_passages(conn)]


def study(
    conn: sqlite3.Connection,
    passage_id: int,
    when: datetime,
    verdict: str = "correct",
    flagged: bool = False,
    scheduled: bool = True,
) -> None:
    """Ask, answer and grade one question on a passage at a given time, as a turn leaves it.

    Args:
        conn: The database.
        passage_id: The passage.
        when: When it was answered.
        verdict: The grade. "correct" on a first study brings it back after 2
            days, and "incorrect" after 1.
        flagged: Whether you flagged the question.
        scheduled: False for a closed tab: Next or Stop was never pressed.
    """
    question = SimpleNamespace(question="Why?", key_points=[], quote="In classification")
    save_questions(conn, passage_id, [question], "v")
    question_id = list_questions(conn, passage_id)[-1]["id"]
    grade = Grade(quotes=[], missing=[], wrong=[], extras=[], verdict=verdict)
    attempt_id = save_attempt(conn, question_id, "s", "a", "a", grade, True, "v", "m", "s")
    conn.execute(
        "UPDATE attempts SET created_at = ? WHERE id = ?", (f"{when:%Y-%m-%d %H:%M:%S}", attempt_id)
    )
    mark_question_used(conn, question_id)
    if flagged:
        save_flag(conn, question_id, "ambiguous", None)
    if scheduled:
        schedule_answer(conn, attempt_id)


# --- Review: one list for the number and the passages ------------------------------------


def test_reviews_wait_from_their_due_day_oldest_first() -> None:
    """Studied over three days: only the due ones are listed, the oldest due date first."""
    conn, (one, two, three, _new) = passages(4)
    study(conn, one, NOW - 2 * DAY)  # correct: due today
    study(conn, two, NOW - 5 * DAY)  # correct: due 3 days ago
    study(conn, three, NOW - DAY)  # correct: due tomorrow
    assert waiting_reviews(conn, NOW) == [two, one]
    assert pick_review(conn, NOW) == two
    assert count_choices(conn, NOW) == {"new": 1, "reviews": 2}
    assert waiting_reviews(conn, NOW + DAY) == [two, one, three]


def test_a_review_asked_today_or_skipped_isnt_waiting() -> None:
    """A flagged review stays due, but it isn't asked again the same day; a skipped one never is."""
    conn, (one, two, three) = passages(3)
    for passage_id in (one, two, three):
        study(conn, passage_id, NOW - 5 * DAY)
    study(conn, one, NOW, flagged=True)
    save_skip(conn, two, "no question passed")
    assert waiting_reviews(conn, NOW) == [three]
    # The next study day, the flagged one is back.
    assert waiting_reviews(conn, NOW + DAY) == [one, three]


def test_no_review_waiting_gives_none_and_the_day_of_the_next_one() -> None:
    """Studied today: nothing to review yet, and the next review is on the earliest due day."""
    conn, (one, two) = passages(2)
    assert next_review_day(conn, NOW) is None  # nothing studied
    study(conn, one, NOW, "correct")
    study(conn, two, NOW, "incorrect")
    assert pick_review(conn, NOW) is None
    assert next_review_day(conn, NOW) == study_day(NOW + DAY)


def test_a_passage_flagged_today_is_next_due_tomorrow() -> None:
    """Its due date is still today, but it can't be asked again before tomorrow."""
    conn, (one,) = passages(1)
    study(conn, one, NOW, flagged=True)
    assert pick_review(conn, NOW) is None
    assert next_review_day(conn, NOW) == study_day(NOW + DAY)


# --- New passage, and the reviews it owes ------------------------------------------------


def a_pile(waiting: int, new: int = 5) -> tuple[sqlite3.Connection, list[int], list[int]]:
    """Make a database where reviews piled up during a long break.

    Args:
        waiting: How many reviews are waiting.
        new: How many passages were never studied.

    Returns:
        The connection, the waiting passages (all due on one day, so in book
        order) and the new ones.
    """
    conn, ids = passages(waiting + new)
    for passage_id in ids[:waiting]:
        study(conn, passage_id, NOW - 14 * DAY)
    return conn, ids[:waiting], ids[waiting:]


def test_above_20_waiting_new_passages_and_reviews_take_turns() -> None:
    """After a break, the first press still gives a new passage; then every second is a review."""
    conn, old, new = a_pile(ALTERNATE_ABOVE + 5)
    picked = []
    for _press in range(5):
        passage_id = pick_new(conn, NOW)
        picked.append(passage_id)
        study(conn, passage_id, NOW)
    assert picked == [new[0], old[0], new[1], old[1], new[2]]
    # The next day starts with a new passage again.
    assert pick_new(conn, NOW + DAY) == new[3]


def test_at_20_waiting_new_passage_only_gives_new_ones() -> None:
    """The rule is for more than 20, so a normal pile never gets in the way."""
    conn, _old, new = a_pile(ALTERNATE_ABOVE)
    study(conn, new[0], NOW)
    assert pick_new(conn, NOW) == new[1]


def test_reviews_you_already_did_that_day_count() -> None:
    """Two reviews first: then two new passages in a row, before one is owed."""
    conn, old, new = a_pile(ALTERNATE_ABOVE + 5)
    study(conn, old[0], NOW)
    study(conn, old[1], NOW)
    picked = []
    for _press in range(4):
        passage_id = pick_new(conn, NOW)
        picked.append(passage_id)
        study(conn, passage_id, NOW)
    assert picked == [new[0], new[1], new[2], old[2]]


def test_no_new_passage_left_gives_none_even_with_reviews_waiting() -> None:
    """The button's number is 0 then, so it doesn't quietly turn into a second Review."""
    conn, _old, _new = a_pile(ALTERNATE_ABOVE + 5, new=0)
    assert count_choices(conn, NOW) == {"new": 0, "reviews": 25}
    assert pick_new(conn, NOW) is None


# --- What counts as today ----------------------------------------------------------------


def test_asked_today_tells_a_first_study_from_a_review() -> None:
    """Passage 1 was studied before, 2 is studied for the first time today, 3 was yesterday's."""
    conn, (one, two, three) = passages(3)
    study(conn, one, NOW - 5 * DAY)
    study(conn, one, NOW)
    study(conn, two, NOW)
    study(conn, three, NOW - DAY)
    assert asked_today(conn, NOW) == ({two}, {one})


def test_the_start_screen_counts_an_answer_left_in_a_closed_tab() -> None:
    """Never scheduled, so it isn't in the list until the catching up gives it its due date."""
    conn, (one,) = passages(1)
    study(conn, one, NOW - 5 * DAY, scheduled=False)
    assert count_choices(conn, NOW) == {"new": 0, "reviews": 0}
    assert counts_at_start(conn, NOW) == {"new": 0, "reviews": 1}


# --- The line above the question ---------------------------------------------------------


@pytest.mark.parametrize("button", ["review", None])
def test_the_label_says_new_or_review(button: str | None) -> None:
    """By what the passage is to you, so a typed topic gets the right word too."""
    conn, (one, two) = passages(2)
    study(conn, one, NOW - 5 * DAY)
    assert question_label(conn, one, button, NOW) == "Review"
    assert question_label(conn, two, button, NOW) == "New passage"


def test_the_label_explains_a_review_you_got_from_new_passage() -> None:
    """You asked for something new and got a review: the line says why."""
    conn, old, _new = a_pile(24)
    assert question_label(conn, old[0], "new", NOW) == (
        "Review (24 are waiting, so every second question is one)"
    )
