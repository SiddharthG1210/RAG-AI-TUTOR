"""Scheduling: turn a turn's final grade into the day its passage should come back.

M4 concept "Scheduling with FSRS". FSRS (Free Spaced Repetition Scheduler)
estimates how fast your memory of a passage fades, and picks the day your
chance of remembering it drops to about 90%: reviewing earlier teaches you
little, and later you'd have to learn it again. The ``fsrs`` library does the
maths. This module decides what to tell it, and saves what it says.

Three words from the library:

- **Card** (``fsrs.Card``): what FSRS knows about one passage: how strong
  your memory of it is ("stability", in days), its difficulty (1 to 10), when
  it was last reviewed and when it's due. The library remembers nothing
  between calls, so the card is what carries a passage's history. We keep it
  in the cards table.
- **Rating** (``fsrs.Rating``): the one thing FSRS is told after a review:
  ``Again`` (forgot), ``Hard`` (remembered with difficulty), ``Good``
  (remembered) or ``Easy``, which this tutor never gives, because a grade
  doesn't show how little effort an answer took.
- **Scheduler** (``fsrs.Scheduler``): the formulas and their settings. Old
  card + rating + the time now → updated card, with its new due date.

The chain, with the "Classification" example (passage 21, first study, graded
"incorrect", then corrected by you to "partly correct"):

    result, question_id, passage_id        what the turn leaves behind
       │ schedule_passage() collects what the rating depends on
    "partly correct", "typed", flagged = False
       │ pick_rating()      (None: flagged, or no grade → no update, no log line)
    Rating.Hard
       │ load_card()        the saved card, or a new one on a first study
    Rating.Hard + old card (new, due now)
       │ update_card()      FSRS runs here, and only here
    updated card (due tomorrow)
       │ save_card(), save_review()   (tutor.db)
    rows in cards and review_log

``schedule_passage()`` runs the whole chain, and ``schedule_answer()`` decides
whether an answer gets that far: each answer counts once, and a passage is
rated at most once per study day. Two steps of the study loop
(``tutor.graph.nodes``) start it, and so does the start screen, which counts
the waiting reviews before any session exists (``tutor.picking``):

    you move on or stop ─────► schedule ─────────► schedule_answer()  this turn's answer
    a session starts ────────► catch_up ─────────► schedule_missed_answers()
    the start screen counts ─► counts_at_start ──►    └─► schedule_answer()  each answer
                                                          that never got that far

Next and Stop come after your last chance to correct the grade or flag the
question, so FSRS always gets your final grade.
"""

import sqlite3
from datetime import UTC, datetime, timedelta, tzinfo

from fsrs import Card, Rating, Scheduler

from tutor.db import (
    attempt_question_type,
    get_attempt,
    get_card,
    get_flag,
    get_mark,
    get_question,
    list_reviews,
    list_unlogged_attempts,
    save_card,
    save_review,
    utc_text,
)
from tutor.grading import Grade, GradedAnswer

SCHEDULER = Scheduler(learning_steps=(), relearning_steps=())
"""FSRS with its default settings (90% target recall), except no learning steps.

Learning steps are FSRS's short first gaps (1 and 10 minutes by default). They
would bring a passage back within the same session, so they're off: every gap
is a whole number of days, at least 1. The library also shifts gaps of 3 days
or more by a small random amount ("fuzzing"), so that passages studied on the
same day don't all come due together.
"""

STUDY_DAY_START = timedelta(hours=4)
"""How long after midnight a study day starts: 4 am, so a session that runs past
midnight stays in one day (PLAN.md › Decisions › Study days)."""


def pick_rating(final_verdict: str | None, question_type: str, flagged: bool) -> Rating | None:
    """Translate one turn's final grade into the rating FSRS understands.

    The rules are PLAN.md › Decisions › "FSRS ratings" and "Grades on flagged
    questions". It never touches the database, so every case is easy to test.

    Args:
        final_verdict: ``GradedAnswer.final_verdict``: "correct", "partly
            correct" or "incorrect" (yours if you corrected the grade), or
            ``None`` when the turn has no grade.
        question_type: ``"typed"`` or ``"mc"`` (multiple choice).
        flagged: Whether you flagged the question.

    Returns:
        The rating, or ``None`` when this answer says nothing about your
        memory, so FSRS shouldn't be told anything.

    Raises:
        ValueError: If a typed answer's verdict isn't one of the three.
    """
    # The checks run from top to bottom, and each ``return`` hands its answer
    # back and ends the function. So a check can count on the ones above it:
    # by check 3, every wrong answer has already been dealt with.
    #
    # 1. FSRS isn't told anything. A flag says something about the question,
    #    not about your memory, and with no grade there's nothing to translate.
    if final_verdict is None or flagged:
        return None
    # 2. A wrong answer means you forgot, however the question was asked.
    if final_verdict == "incorrect":
        return Rating.Again
    # 3. A right multiple-choice pick. It only earns Hard, because recognising
    #    the answer among the options is easier than recalling it.
    if question_type == "mc":
        return Rating.Hard
    # 4. A typed answer. Partly correct is Hard: you still remembered part of
    #    the idea.
    if final_verdict == "partly correct":
        return Rating.Hard
    if final_verdict == "correct":
        return Rating.Good
    # Only a misspelled verdict gets this far. Stopping with an error is safer
    # than guessing: a wrong Good would put the passage off for days.
    raise ValueError(f"{final_verdict!r} isn't a verdict, so it has no rating.")


def load_card(conn: sqlite3.Connection, passage_id: int, now: datetime) -> Card:
    """Get a passage's card: the saved one, or a new one if this is its first study.

    Args:
        conn: An open connection.
        passage_id: The passage.
        now: The time now, in UTC: a new card is due straight away.

    Returns:
        The FSRS card. A new one isn't saved here; ``schedule_passage()``
        saves it.
    """
    row = get_card(conn, passage_id)
    if row is None:
        # card_id is the library's own label for a card. Left out, it makes
        # one up from the clock; the passage's id says which passage it is.
        return Card(card_id=passage_id, due=now)
    # from_json() rebuilds the Card object from the text save_card() stored.
    return Card.from_json(row["card"])


def update_card(card: Card, rating: Rating, now: datetime) -> Card:
    """Ask FSRS for the updated card after one review. The only place FSRS runs.

    Args:
        card: The passage's card before this review.
        rating: How well you remembered it.
        now: When the review happened, in UTC. FSRS compares it with the
            card's last review: remembering after a longer gap is stronger
            evidence.

    Returns:
        A new card with its new due date. The one passed in isn't changed.
    """
    # review_card() hands back a pair: the updated card, and the library's own
    # log entry. The underscore says we leave that one unused on purpose: our
    # review_log table also keeps the passage and the attempt.
    updated_card, _log_entry = SCHEDULER.review_card(card, rating, now)
    return updated_card


def schedule_passage(
    conn: sqlite3.Connection,
    passage_id: int,
    question_id: int,
    result: GradedAnswer,
    now: datetime,
) -> Card:
    """Run the whole chain for one finished turn: final grade → rating → card → saved.

    Args:
        conn: An open connection.
        passage_id: The turn's passage.
        question_id: The turn's question.
        result: What ``grade_answer()`` handed back, with your own verdict in
            it if you gave one.
        now: When you answered, in UTC. The study loop passes the study day
            (``study_day()``), and a test can pass any date.

    Returns:
        The passage's card as saved.
    """
    # 1. Collect what the rating depends on. final_verdict is your own grade if
    #    you corrected it, else the tutor's if its quotes checked out, else
    #    None. get_flag() gives the flag's row, or None if there's no flag.
    final_verdict = result.final_verdict
    question_type = attempt_question_type(conn, result.attempt_id)
    flagged = get_flag(conn, question_id) is not None
    # 2. Pick the rating. None means FSRS isn't told anything.
    rating = pick_rating(final_verdict, question_type, flagged)
    # 3. Load the passage's card, as its last review left it.
    card = load_card(conn, passage_id, now)
    # 4. With a rating, FSRS moves the due date. Without one the card stays as
    #    it was, already due, so the passage comes back with another question.
    if rating is not None:
        card = update_card(card, rating, now)
    # 5. Save. "with conn:" makes everything inside it one unit: all of it is
    #    saved, or none of it. The card is saved even without a rating:
    #    a passage stops counting as new once it was asked, so without a card
    #    it would never come back.
    with conn:
        save_card(conn, passage_id, card)
        if rating is not None:
            save_review(conn, passage_id, rating, now, result.attempt_id)
    # 6. Hand the card back, so the caller can read its new due date.
    return card


# --- Which answers reach the chain, and on which day --------------------------------------


def study_day(moment: datetime, zone: tzinfo | None = None) -> datetime:
    """Turn a moment into its study day: the one date FSRS gets for that whole day.

    FSRS rounds the time between two reviews down to whole days. Given exact
    times, a review 22 hours after the last one would count as the same day
    and earn almost nothing. Given study days, it counts as the next day.

    Args:
        moment: A moment with a time zone, e.g. 18:40 UTC on 28 December.
        zone: Your time zone. Left out, it's the computer's own. Tests pass
            one, so they give the same result on every computer.

    Returns:
        12:00 UTC on the study day's date. Every moment in one study day
        gives exactly the same value, so two days can be compared with
        ``==`` and ``<``.
    """
    # astimezone() writes the same moment in another time zone's clock time
    # (None: this computer's). Taking 4 hours off then moves everything
    # before 4 am into the day before.
    day = (moment.astimezone(zone) - STUDY_DAY_START).date()
    return datetime(day.year, day.month, day.day, 12, tzinfo=UTC)


def saved_on(timestamp: str) -> datetime:
    """Find the study day a time saved by SQLite falls on.

    Args:
        timestamp: What SQLite's CURRENT_TIMESTAMP wrote, e.g. "2026-10-22
            12:25:32".

    Returns:
        The study day, as ``study_day()`` writes it.
    """
    # CURRENT_TIMESTAMP is in UTC, but its text doesn't say so. replace()
    # adds the missing time zone.
    return study_day(datetime.fromisoformat(timestamp).replace(tzinfo=UTC))


def answered_on(attempt: sqlite3.Row) -> datetime:
    """Find the study day an answer was given on.

    Args:
        attempt: A row of the attempts table.

    Returns:
        The study day, as ``study_day()`` writes it.
    """
    return saved_on(attempt["created_at"])


def load_result(conn: sqlite3.Connection, attempt: sqlite3.Row) -> GradedAnswer:
    """Rebuild a saved answer's ``GradedAnswer``, with your own grade in it if you gave one.

    Args:
        conn: An open connection.
        attempt: A row of the attempts table.

    Returns:
        The ``GradedAnswer``, whose ``final_verdict`` is the grade that counts.
    """
    mark = get_mark(conn, attempt["id"])
    # Scheduling only reads the verdict, so the Grade's lists stay empty. The
    # verdict has a column of its own, which stays readable even if the saved
    # JSON's shape changes one day.
    grade = Grade(quotes=[], missing=[], wrong=[], extras=[], verdict=attempt["verdict"])
    return GradedAnswer(
        attempt["id"],
        grade,
        supported=bool(attempt["supported"]),
        reused=False,
        # A mark without a verdict of yours means you agreed with the tutor's.
        your_verdict=None if mark is None else mark["your_verdict"],
    )


def schedule_answer(conn: sqlite3.Connection, attempt_id: int) -> Card | None:
    """Schedule one saved answer's passage, unless the answer mustn't count.

    It reads everything from the database by the attempt's id, so it works the
    same for the answer on your screen and for one from last week.

    Args:
        conn: An open connection.
        attempt_id: The answer's row in the attempts table.

    Returns:
        The passage's card as saved, or ``None`` if nothing was done, because:

        - this answer already counted, or
        - its passage was already rated on that study day or later (the same
          passage open in two tabs: only the first answer counts).
    """
    attempt = get_attempt(conn, attempt_id)
    passage_id = get_question(conn, attempt["question_id"])["passage_id"]
    # The day you answered, not the day you pressed Next.
    day = answered_on(attempt)
    for review in list_reviews(conn, passage_id):
        if review["attempt_id"] == attempt_id or review["reviewed_at"] >= utc_text(day):
            return None
    result = load_result(conn, attempt)
    return schedule_passage(conn, passage_id, attempt["question_id"], result, day)


def schedule_missed_answers(conn: sqlite3.Connection, now: datetime) -> None:
    """Schedule the answers from earlier study days that never reached Next or Stop.

    A closed tab, a server restart or the free limit can end a session while
    a grade is still on the screen. If that was the passage's first study, it
    isn't new any more and has no card, so without this it would never come
    back. The first run also gives a card to every passage studied before M4.

    Args:
        conn: An open connection.
        now: The time now. Today's answers are left alone: their grades may
            still be open in another tab, where you can correct them.
    """
    today = study_day(now)
    # Oldest first, so each passage's answers reach FSRS in the order you gave
    # them. An answer FSRS was never told about (a flagged question, no grade)
    # has no line in the log, so it's looked at again each time. That's
    # harmless: with no rating, its card is saved again unchanged.
    for attempt in list_unlogged_attempts(conn):
        if answered_on(attempt) < today:
            schedule_answer(conn, attempt["id"])
