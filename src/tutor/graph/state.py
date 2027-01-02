"""What the study loop carries from step to step (``State``), and what every step can reach.

``Context`` is what every step can reach: the database connection, the study
session's id and the clock.

A value goes in the state when one node makes it and a later node needs it.
LangGraph starts the state from the dict given to ``graph.invoke()``, then
merges each node's returned dict into it, key by key: a new key is added, an
existing key is replaced. Each key here is written by exactly one node, so no
node can overwrite another's work by accident. Three keys have two writers, but
never in the same turn: ``topic`` and ``button`` (you at the start, then
``wait_for_next`` after each turn) and ``shown`` (``show`` after a grade, or
``nothing_to_ask`` when no passage was picked). ``book_answer`` and ``feedback`` have two
writers in a row on purpose: ``ask_book`` fills ``book_answer`` and
``wait_for_next`` clears it after handing it out; ``wait_for_next`` fills
``feedback`` and ``save_feedback`` clears it once saved. ``save_feedback``
also rewrites ``result`` and ``shown`` after ``grade`` and ``show`` wrote
them, so both always carry your final grade (M3 concept "Capturing your
feedback"). ``pick_passage`` sets ``turn_type`` and ``write_tries``, and
``fall_back_to_typed`` changes both when multiple choice didn't work out for
the passage (M3 concept "Multiple-choice questions").

The state keeps ids, not database rows. From the M1 concept "Pausing for your
answer", LangGraph saves the state whenever the graph pauses, and its saver
can store numbers, text, lists, dicts and dataclasses, but not a
``sqlite3.Row``. The database stays the one source of truth: a node that
needs a row reads it by its id.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypedDict

from tutor.grading import GradedAnswer


class State(TypedDict):
    """The keys one study turn carries from node to node.

    A ``TypedDict`` is a plain ``dict`` at run time; the class only lists
    which keys it has and the type of each, so LangGraph (and the editor)
    know them.

    The turn: pick_passage → pick_question → ask → grade → show →
    wait_for_next → schedule, with the forks from the M1 concept "Conditional
    edges" (see build.py).
    """

    # Each key: who writes it → who reads it later.
    # The topic you typed, or None when you pressed a button instead (you, at
    # START → pick_passage).
    topic: str | None
    # The button you pressed: "new" (New passage) or "review" (Review), or None
    # for a typed topic (you, at START → pick_passage, nothing_to_ask). It stays
    # until your next reply, so when a passage is skipped, pick_passage still
    # knows which button to pick again for. M4 concept "New and Review".
    button: str | None
    # What the whole session asks: "typed", "mc" or "mixed" (you, at START →
    # pick_passage). No node changes it. Left out, the session is typed.
    # M3 concept "Multiple-choice questions".
    answer_type: str
    # What this turn asks: "typed" or "mc" (pick_passage, or
    # fall_back_to_typed → pick_question, its routing function).
    turn_type: str
    # The picked passage's id, or None when there's nothing to ask: no passage
    # close enough to the typed topic, or none left behind the button
    # (pick_passage → its routing function, pick_question, show).
    passage_id: int | None
    # The line above the question: "New passage", or "Review" with the reason
    # when you pressed New passage; "" when there's nothing to ask
    # (pick_passage → ask and wait_for_next, which hand it out). M4 concept
    # "New and Review".
    label: str
    # The picked question's id, or None when no written question passed its
    # quote check (pick_question → its routing function, ask, grade).
    question_id: int | None
    # How many times this passage's questions were written this turn: reset
    # to 0 by pick_passage, plus 1 each time pick_question writes
    # (pick_question → its routing function, which allows 2 tries).
    write_tries: int
    # Your answer (ask → grade): the text you typed, or for multiple choice
    # the position of the option you picked, from 0 to 3.
    answer: str | int
    # What grade_answer() handed back (grade → show, schedule). save_feedback
    # replaces it with a copy carrying your verdict, so it always holds the
    # final grade. It stays here until the next grade, so after a topic the
    # material doesn't cover it's still the turn before's: a node that reads it
    # checks shown["kind"] first.
    result: GradedAnswer
    # What the page (or the terminal) shows at the end of a turn: the grade and
    # the passage, or a message instead (show or nothing_to_ask → wait_for_next,
    # which hands it out in its pause note; schedule reads its "kind" to tell
    # whether the turn had a question). M1 concept "API and UI": a node
    # can't show anything itself, because in the web server print() only
    # reaches the server's console. Only plain strings, lists and bools go in
    # it, so the checkpointer can save it and Gradio can send it to the browser.
    shown: dict
    # True when passages close to the typed topic exist but you've already
    # been asked about each one today (or it's skipped), as opposed to
    # nothing close at all (pick_passage → nothing_to_ask, which says which).
    nothing_new: bool
    # Your reply at the pause after a turn: True to stop the session
    # (wait_for_next → its routing function, and schedule's). The same reply
    # sets the next turn's topic or button.
    stop: bool
    # A question for Ask the book, typed at the pause after a turn, or None
    # (wait_for_next → its routing function, ask_book). M2 concept "Answers
    # grounded in several passages".
    book_question: str | None
    # What the screen shows for that question: the cited answer, or a message
    # instead, as a plain dict (ask_book → wait_for_next, which hands it out
    # with the next pause). wait_for_next clears it once it's been shown, so
    # it never appears under the next turn.
    book_answer: dict | None
    # Your feedback on the turn, typed at the pause after it, or None
    # (wait_for_next → its routing function, save_feedback, which clears it).
    # M3 concept "Capturing your feedback". One of:
    #   {"grade": "partly correct"}                        "Grade is wrong"
    #   {"flag": {"reason": "ambiguous", "note": "…"}}     "Flag"
    # On a grade in the grading report's fixed sample (M3 concept "Measuring
    # the grader"), the first {"grade": ...} is your answer to "Is this grade
    # right?" instead, and save_feedback saves it as a sampled mark.
    feedback: dict | None


def utc_now() -> datetime:
    """Read the real clock, in UTC. A ``Context`` uses it unless it's given another clock."""
    return datetime.now(UTC)


@dataclass(frozen=True)
class Context:
    """What every node needs that isn't part of the state: the connection, session id and clock.

    No node makes any of them, and they stay the same for the whole session,
    so they fail the state's test. The connection also can't be saved: it's a
    live link to ``data/tutor.db``, not a value. LangGraph's "runtime
    context" exists for exactly this. The starter passes it with every call,
    as ``graph.invoke(..., context=Context(conn=conn, session_id=...))``:
    LangGraph saves the state when the graph pauses, but never the context,
    so a resumed call must hand it over again. Every node reads it as
    ``runtime.context``.

    Attributes:
        conn: The open connection to the tutor's database.
        session_id: The study session's id. It's also LangGraph's thread id,
            which names the paused turn to resume, and it's saved with each
            attempt, so a session's answers can be found again.
        clock: A function that gives the time now, in UTC (M4 concept
            "Scheduling with FSRS"). It's a function rather than a time,
            because a terminal session keeps one Context for hours. A test
            passes its own, so it can jump to the next day.
    """

    conn: sqlite3.Connection
    session_id: str
    clock: Callable[[], datetime] = utc_now


# graph.invoke({...}, context=Context(conn=..., session_id=...))  ← you hand LangGraph the Context
#                                                       with EVERY call (a resume too)
#         │
#         ▼
# LangGraph calls each node as  node(state, runtime)    ← it puts the Context inside "runtime"
#         │
#         ▼
# inside the node:
#     conn = runtime.context.conn                       ← the node takes conn out
#     pick_new(conn, now)                               ← and passes it to the tool's conn parameter
