"""Picking: which passage each button gives you, and the number each button shows.

M4 concept "New and Review". FSRS (``tutor.scheduling``) works out the day each
passage should come back. This module is what acts on those days. Two buttons
ask for a passage:

- **New passage**: the next one in book order that you've never been asked about.
- **Review**: the one that has waited longest since the day it was due.

Everything is worked out from the database each time it's needed, and nothing
is kept in between, so a number can't fall out of step with what's behind it.
There's no LLM call here, and no writing except the catching up in
``counts_at_start()``.

The chain, for 24 passages waiting and one new passage already studied today:

    cards, skipped_passages, attempts          (tutor.db)
       │ waiting_reviews()     due by today, minus skipped, minus asked today
    [1, 2, 4, 20, …]           24 passage ids, oldest due date first
       ├─► count_choices()     its length → the number on Review
       ├─► pick_review()       its first item → what Review asks
       └─► pick_new()          longer than 20, and one review owed → its first item too
    1
       │ question_label()
    "Review (24 are waiting, so every second question is one)"

**Every date here is a study day** (``study_day()``): it starts at 4 am, and
12:00 UTC on its date stands for the whole day. So "today" means the same
thing to the due dates, the answers and the buttons.
"""

import sqlite3
from datetime import datetime, timedelta

from tutor.db import list_answer_times, list_due_dates, list_new_passages, utc_text
from tutor.scheduling import saved_on, schedule_missed_answers, study_day

ALTERNATE_ABOVE = 20
"""With more than this many reviews waiting, New passage gives a review every
second time (PLAN.md › Decisions › New passages and reviews). Without it,
someone who never presses Review would forget most of what they studied."""


def asked_today(conn: sqlite3.Connection, now: datetime) -> tuple[set[int], set[int]]:
    """Find the passages you've already answered a question about this study day.

    A passage is picked at most once per study day, so every way of picking
    leaves these out. They come in two sets, because ``pick_new()`` compares
    how many of each there are.

    Args:
        conn: An open connection.
        now: The time now, in UTC.

    Returns:
        ``(studied, reviewed)``: the ids of the passages you studied for the
        first time today, and of those you'd already studied on an earlier
        day. It doesn't matter whether a button or a typed topic picked them.
    """
    today = study_day(now)
    studied: set[int] = set()
    reviewed: set[int] = set()
    for row in list_answer_times(conn):
        if saved_on(row["last_at"]) == today:
            # First answered today as well? Then today was its first study.
            first_study = saved_on(row["first_at"]) == today
            (studied if first_study else reviewed).add(row["passage_id"])
    return studied, reviewed


def waiting_reviews(conn: sqlite3.Connection, now: datetime) -> list[int]:
    """List the passages waiting for review, the oldest due date first.

    This one list gives both the number on the Review button and the passages
    behind it, so the two can't disagree.

    Args:
        conn: An open connection.
        now: The time now, in UTC.

    Returns:
        The passages' ids. Left out: skipped passages, and those asked today.
        A due date in the past isn't enough on its own: after a flagged
        question FSRS is told nothing, so the passage stays due, and only
        "asked today" stops it from coming straight back.
    """
    studied, reviewed = asked_today(conn, now)
    # utc_text() writes today the way the cards table does, so comparing the
    # two texts compares the dates. "|" joins two sets.
    today = utc_text(study_day(now))
    return [
        row["passage_id"]
        for row in list_due_dates(conn)
        if row["due"] <= today and row["passage_id"] not in studied | reviewed
    ]


def next_review_day(conn: sqlite3.Connection, now: datetime) -> datetime | None:
    """Find the study day the next review is due, for when none is waiting now.

    Args:
        conn: An open connection.
        now: The time now, in UTC.

    Returns:
        The study day, tomorrow at the earliest; ``None`` when no passage has
        a due date yet.
    """
    tomorrow = study_day(now) + timedelta(days=1)
    # A passage flagged today is still due today, but it can't be asked again
    # before tomorrow. max() turns its date into tomorrow, and leaves later
    # dates as they are. min(..., default=None) gives None for no dates.
    return min(
        (max(datetime.fromisoformat(row["due"]), tomorrow) for row in list_due_dates(conn)),
        default=None,
    )


def count_choices(conn: sqlite3.Connection, now: datetime) -> dict[str, int]:
    """Count what's behind each button.

    Args:
        conn: An open connection.
        now: The time now, in UTC.

    Returns:
        ``{"new": 38, "reviews": 10}``: the passages left to study, and the
        reviews waiting. A plain dict, because it travels in a pause's note.
    """
    return {"new": len(list_new_passages(conn)), "reviews": len(waiting_reviews(conn, now))}


def counts_at_start(conn: sqlite3.Connection, now: datetime) -> dict[str, int]:
    """Count what's behind each button before a session exists, for the start screen.

    An answer from an earlier day that never reached Next or Stop has no due
    date yet. A session's first step schedules those, but the start screen
    comes before any session, so without catching up first its number could be
    too low. Catching up twice changes nothing.

    Args:
        conn: An open connection.
        now: The time now, in UTC.

    Returns:
        What ``count_choices()`` gives.
    """
    schedule_missed_answers(conn, now)
    return count_choices(conn, now)


def pick_review(conn: sqlite3.Connection, now: datetime) -> int | None:
    """Pick what Review asks: the passage that has been due the longest.

    Args:
        conn: An open connection.
        now: The time now, in UTC.

    Returns:
        The passage's id, or ``None`` when no review is waiting.
    """
    waiting = waiting_reviews(conn, now)
    return waiting[0] if waiting else None


def pick_new(conn: sqlite3.Connection, now: datetime) -> int | None:
    """Pick what New passage asks: the next new passage, or a review if one is owed.

    While more than ``ALTERNATE_ABOVE`` reviews are waiting, each passage you
    study for the first time that day needs one review that day. So the first
    press always gives something new, even after a long break, and after that
    new passages and reviews take turns. It's counted by day, from the saved
    answers, so starting a new session doesn't avoid it, and reviews you did
    with the Review button count too.

    Args:
        conn: An open connection.
        now: The time now, in UTC.

    Returns:
        The passage's id, or ``None`` when every passage has been studied or
        skipped, even if reviews are waiting: the button's number is 0 then,
        and Review is the button for those.
    """
    new_passages = list_new_passages(conn)
    if not new_passages:
        return None
    waiting = waiting_reviews(conn, now)
    studied, reviewed = asked_today(conn, now)
    if len(waiting) > ALTERNATE_ABOVE and len(studied) > len(reviewed):
        return waiting[0]
    return new_passages[0]["id"]


def question_label(
    conn: sqlite3.Connection, passage_id: int, button: str | None, now: datetime
) -> str:
    """Write the line above a question: whether its passage is new to you or a review.

    It never names the section, because that could give away part of the answer.

    Args:
        conn: An open connection.
        passage_id: The passage that was picked.
        button: The button you pressed, ``"new"`` or ``"review"``, or
            ``None`` for a typed topic.
        now: The time now, in UTC.

    Returns:
        "New passage" or "Review". When you pressed New passage and got a
        review, it says why, or the button would look broken.
    """
    if any(row["id"] == passage_id for row in list_new_passages(conn)):
        return "New passage"
    if button == "new":
        waiting = len(waiting_reviews(conn, now))
        return f"Review ({waiting} are waiting, so every second question is one)"
    return "Review"
