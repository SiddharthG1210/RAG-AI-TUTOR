"""Tests for ``tutor.graph.build``: whole study sessions, run through LangGraph.

``tests/test_nodes.py`` calls each node on its own; these tests run the
compiled graph the way ``scripts/study.py`` does, to check the wiring: every
node runs in order and hands the next one what it needs, every fork (M1
concept "Conditional edges") takes the right arrow, and both pauses (M1
concept "Pausing for your answer") stop the graph and resume it in the right
place. The routing functions are also called on their own, with plain dicts.

The graph pauses at ``interrupt()``, so a test plays the caller: ``run()``
starts the graph, then answers each pause from a list of scripted replies
and resumes it, exactly like the loop in ``scripts/study.py``. The LLM tools
and ``search`` are swapped for fakes (see ``tests/test_nodes.py``), and the
database is in memory.
"""

import random
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.graph import END
from langgraph.types import Command

from tutor.db import (
    connect,
    get_attempt,
    get_card,
    get_question,
    list_due_dates,
    list_passages,
    list_reviews,
    save_attempt,
    save_chapter,
    save_mc_questions,
    save_questions,
    skipped_passage_ids,
    utc_text,
)
from tutor.grading import Grade, GradedAnswer
from tutor.graph import nodes
from tutor.graph.build import (
    build_graph,
    route_after_pick_passage,
    route_after_pick_question,
    route_after_schedule,
    route_after_wait_for_next,
)
from tutor.graph.state import Context
from tutor.ingest.pdf import Paragraph, Topic
from tutor.llm import UnusableAnswer
from tutor.mc import Option, PoolQuestion
from tutor.picking import ALTERNATE_ABOVE, waiting_reviews
from tutor.scheduling import answered_on, study_day

GRADE = Grade(quotes=["much easier"], missing=[], wrong=[], extras=[], verdict="correct")
SESSION = "session-1"
STOP = {"stop": True, "topic": None}
"""The reply to the "next" pause that ends the session."""
NEW = {"stop": False, "topic": None, "button": "new"}
"""The reply to the "next" pause that starts another turn with New passage."""
REVIEW = {"stop": False, "topic": None, "button": "review"}
"""The reply to the "next" pause that starts another turn with Review."""
ASK = {"stop": False, "topic": None, "ask": "How is tagging different from classification?"}
"""The reply to the "next" pause that asks the book a question (M2)."""
BOOK_ANSWER = {"question": ASK["ask"], "kind": "not_covered", "message": "…", "searches": 1}
"""What the fake Ask the book hands the study loop to show."""


def passages(count: int = 1) -> sqlite3.Connection:
    """Make an in-memory database with passages of 1.3.1.2 Classification and no questions.

    Args:
        count: How many passages.

    Returns:
        The connection.
    """
    conn = connect(":memory:")
    topic = Topic("1.3.1.2", "Classification", 4, 49, "9")
    paragraphs = [
        [Paragraph("1.3.1.2", 49, "9", f"It is much easier … ({n})", 49, "9")]
        for n in range(1, count + 1)
    ]
    save_chapter(conn, [topic], {"1.3.1.2": paragraphs})
    return conn


def fake_tools(
    monkeypatch: pytest.MonkeyPatch, failing_writes: dict[int, int], steps: list[str]
) -> None:
    """Swap the two LLM tools for fakes that log each step.

    Args:
        monkeypatch: pytest's fixture.
        failing_writes: How many writes fail for each passage id, before one
            succeeds (a missing id never fails).
        steps: The list each fake appends what it did to.
    """

    def fake_write(conn: sqlite3.Connection, passage: sqlite3.Row) -> list[Any]:
        if failing_writes.get(passage["id"], 0) > 0:
            failing_writes[passage["id"]] -= 1
            steps.append(f"write {passage['id']}: none passed")
            return []
        steps.append(f"write {passage['id']}")
        questions = [SimpleNamespace(question="Why?", key_points=["a point"], quote="much easier")]
        save_questions(conn, passage["id"], questions, "v")
        return questions

    def fake_grade(
        conn: sqlite3.Connection, question: sqlite3.Row, answer: str, session_id: str | None
    ) -> GradedAnswer:
        # Like the real one: save the attempt, with its session id.
        steps.append(f"grade {question['passage_id']}")
        attempt_id = save_attempt(
            conn, question["id"], session_id, answer, answer, GRADE, True, "v", "m", "s"
        )
        return GradedAnswer(attempt_id, GRADE, supported=True, reused=False)

    monkeypatch.setattr(nodes, "write_questions", fake_write)
    monkeypatch.setattr(nodes, "grade_answer", fake_grade)


def run(
    conn: sqlite3.Connection,
    topic: str | None,
    replies: list[Any],
    notes: list[dict] | None = None,
    answer_type: str | None = None,
) -> dict:
    """Play the caller: start a session, answer each pause with the next scripted reply, resume.

    The same loop as ``scripts/study.py``, with replies from a list instead of
    your keyboard.

    Args:
        conn: The database.
        topic: The first turn's topic, or None for the New passage button.
        replies: One reply per pause, in order: an answer (text) for each
            "answer" pause, a ``{"stop": ..., "topic": ...}`` dict for each
            "next" pause.
        notes: If given, every note the pauses hand out is appended to it.
        answer_type: "typed", "mc" or "mixed"; left out of the start if None.

    Returns:
        The final state.

    Raises:
        AssertionError: If the graph pauses more often than there are replies,
            or a reply is left over at the end.
    """
    graph = build_graph()
    config = {"configurable": {"thread_id": SESSION}}
    context = Context(conn=conn, session_id=SESSION)
    start = {"topic": topic, "button": "new" if topic is None else None}
    if answer_type is not None:
        start["answer_type"] = answer_type
    result = graph.invoke(start, config, context=context)
    replies = list(replies)
    while "__interrupt__" in result:
        note = result["__interrupt__"][0].value
        if notes is not None:
            notes.append(note)
        assert replies, f"the graph paused with {note}, but no reply is left"
        result = graph.invoke(Command(resume=replies.pop(0)), config, context=context)
    assert not replies, f"replies left over: {replies}"
    return result


@pytest.mark.parametrize(
    ("passage_id", "expected"), [(7, "pick_question"), (None, "nothing_to_ask")]
)
def test_route_after_pick_passage(passage_id: int | None, expected: str) -> None:
    """A passage → pick its question; none → say why."""
    assert route_after_pick_passage({"passage_id": passage_id}) == expected


@pytest.mark.parametrize(
    ("question_id", "write_tries", "expected"),
    [
        (12, 0, "ask_question"),  # from the pool, nothing written
        (12, 2, "ask_question"),  # the second write worked
        (None, 1, "pick_question"),  # the first write failed: write once more
        (None, 2, "skip_the_passage"),  # the second write failed too
    ],
)
def test_route_after_pick_question(
    question_id: int | None, write_tries: int, expected: str
) -> None:
    """A question → ask it; none after 1 write → write again; none after 2 → skip."""
    state = {"question_id": question_id, "write_tries": write_tries}
    assert route_after_pick_question(state) == expected


@pytest.mark.parametrize(
    ("stop", "book_question", "feedback", "expected"),
    [
        (True, None, None, "schedule"),
        (False, None, None, "schedule"),
        (False, "What is tagging?", None, "ask_the_book"),
        (False, None, {"grade": "correct"}, "save_feedback"),
    ],
)
def test_route_after_wait_for_next(
    stop: bool, book_question: str | None, feedback: dict | None, expected: str
) -> None:
    """A book question → Ask the book; feedback → save it; Next or Stop → schedule the passage."""
    state = {"stop": stop, "book_question": book_question, "feedback": feedback}
    assert route_after_wait_for_next(state) == expected


@pytest.mark.parametrize(("stop", "expected"), [(True, END), (False, "pick_passage")])
def test_route_after_schedule(stop: bool, expected: str) -> None:
    """Stop → the end; else the next turn."""
    assert route_after_schedule({"stop": stop}) == expected


def test_every_name_a_route_returns_is_a_node() -> None:
    """A routing function naming a node that doesn't exist would end the session silently.

    LangGraph only logs a warning ("wrote to unknown channel") and stops, so
    this checks the contract: every name the routing functions can return is
    a node of the compiled graph (``END`` included, as ``"__end__"``).
    """
    node_names = set(build_graph().get_graph().nodes)
    returned = {
        route_after_pick_passage({"passage_id": 7}),
        route_after_pick_passage({"passage_id": None}),
        route_after_pick_question({"question_id": 12, "write_tries": 0}),
        route_after_pick_question({"question_id": None, "write_tries": 1}),
        route_after_pick_question({"question_id": None, "write_tries": 2}),
        route_after_pick_question({"question_id": None, "write_tries": 2, "turn_type": "mc"}),
        route_after_wait_for_next({"stop": True}),
        route_after_wait_for_next({"stop": False}),
        route_after_wait_for_next({"stop": False, "book_question": "What is tagging?"}),
        route_after_wait_for_next({"stop": False, "feedback": {"grade": "correct"}}),
        route_after_schedule({"stop": True}),
        route_after_schedule({"stop": False}),
    }
    assert returned <= node_names


def test_the_first_pause_hands_out_the_question_and_waits() -> None:
    """Call 1 stops at ask_question, handing out the question; nothing is graded yet."""
    conn = passages()
    passage_id = list_passages(conn)[0]["id"]
    save_questions(
        conn, passage_id, [SimpleNamespace(question="Why?", key_points=[], quote="")], "v"
    )
    graph = build_graph()
    config = {"configurable": {"thread_id": SESSION}}

    result = graph.invoke({"button": "new"}, config, context=Context(conn, SESSION))

    note = {"pause": "answer", "label": "New passage", "question": "Why?"}
    assert result["__interrupt__"][0].value == note
    # The checkpointer saved where it stopped: resuming continues in ask_question.
    assert graph.get_state(config).next == ("ask_question",)
    assert conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 0


def test_one_turn_then_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """New passage → questions written → pause for the answer → graded, shown → pause → stop."""
    conn = passages()
    passage_id = list_passages(conn)[0]["id"]
    steps: list[str] = []
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, steps)

    final = run(conn, None, ["it is easier", STOP], notes)

    assert steps == [f"write {passage_id}", f"grade {passage_id}"]
    assert notes[0] == {"pause": "answer", "label": "New passage", "question": "Why?"}
    # The second pause hands out what show packed: the grade and the passage.
    assert notes[1]["pause"] == "next"
    assert notes[1]["shown"]["kind"] == "graded"
    assert notes[1]["shown"]["verdict"] == "correct"
    assert notes[1]["shown"]["passage"]["section"] == "1.3.1.2 Classification"
    assert final["answer"] == "it is easier"
    assert final["result"].grade.verdict == "correct"
    assert final["stop"] is True
    # The question counts as asked only now, after its grade.
    assert get_question(conn, final["question_id"])["used"] == 1
    # The attempt carries the session id.
    assert conn.execute("SELECT session_id FROM attempts").fetchone()[0] == SESSION


def test_next_starts_another_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a turn, New passage studies the next one in book order, then Stop stops."""
    conn = passages(count=2)
    first, second = (row["id"] for row in list_passages(conn))
    steps: list[str] = []
    fake_tools(monkeypatch, {}, steps)

    final = run(conn, None, ["answer one", NEW, "answer two", STOP])

    assert steps == [f"write {first}", f"grade {first}", f"write {second}", f"grade {second}"]
    assert final["passage_id"] == second


def test_the_same_topic_again_moves_on_to_the_next_best_passage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typing a topic again on the same day skips the passages already asked, then says so."""
    conn = passages(count=2)
    rows = list_passages(conn)
    first, second = (row["id"] for row in rows)
    steps: list[str] = []
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, steps)
    monkeypatch.setattr(nodes, "search", lambda _conn, _query: [(0.9, rows[0]), (0.8, rows[1])])
    again = {"stop": False, "topic": "classification"}

    # Turn 1: the best match. Turn 2: the next best. Turn 3: nothing new left.
    run(conn, "classification", ["a", again, "b", again, STOP], notes)

    assert steps == [f"write {first}", f"grade {first}", f"write {second}", f"grade {second}"]
    assert notes[-1]["shown"]["kind"] == "nothing_to_ask"
    assert "Nothing new on 'classification' today" in notes[-1]["shown"]["message"]


def test_a_failed_write_is_tried_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first write saves nothing, the second works: the question is asked and graded."""
    conn = passages()
    passage_id = list_passages(conn)[0]["id"]
    steps: list[str] = []
    fake_tools(monkeypatch, {passage_id: 1}, steps)

    final = run(conn, None, ["it is easier", STOP])

    assert steps == [
        f"write {passage_id}: none passed",
        f"write {passage_id}",
        f"grade {passage_id}",
    ]
    assert final["write_tries"] == 2


def test_two_failed_writes_skip_the_passage_and_pick_another(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Passage 1 fails twice: it's saved as skipped, and passage 2 is studied instead."""
    conn = passages(count=2)
    first, second = (row["id"] for row in list_passages(conn))
    steps: list[str] = []
    fake_tools(monkeypatch, {first: 2}, steps)

    final = run(conn, None, ["it is easier", STOP])

    assert steps == [
        f"write {first}: none passed",
        f"write {first}: none passed",
        f"write {second}",
        f"grade {second}",
    ]
    assert final["passage_id"] == second
    # pick_passage started the count again for passage 2.
    assert final["write_tries"] == 1
    assert conn.execute("SELECT passage_id FROM skipped_passages").fetchone()[0] == first
    # Logged on the console, not shown on the page.
    assert f"Skipping passage {first}" in caplog.text


def test_a_topic_the_material_doesnt_cover_asks_for_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing close: the message is shown, nothing is written or asked, and the session goes on."""
    conn = passages()
    steps: list[str] = []
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, steps)
    monkeypatch.setattr(nodes, "search", lambda _conn, _query: [])

    final = run(conn, "pizza recipes", [STOP], notes)

    assert steps == []
    # Straight to "what next?", not the end, handing out the message to show.
    assert notes == [
        {
            "pause": "next",
            "label": "",
            "shown": {
                "kind": "nothing_to_ask",
                "message": "The material doesn't cover this: 'pizza recipes'.",
            },
            "book_answer": None,
            "counts": {"new": 1, "reviews": 0},
        }
    ]
    assert final["passage_id"] is None


# --- Ask the book during the pause (M2) ----------------------------------------------


def fake_ask_the_book(monkeypatch: pytest.MonkeyPatch, steps: list[str]) -> None:
    """Swap Ask the book's agent, inside the study loop's nodes, for a fake that logs each question.

    Args:
        monkeypatch: pytest's fixture.
        steps: The list the fake appends what it did to.
    """

    def fake_ask(graph: Any, context: Context, question: str) -> dict:
        steps.append(f"ask {question!r}")
        return {"question": question}

    monkeypatch.setattr(nodes, "build_agent_graph", lambda: None)
    monkeypatch.setattr(nodes, "ask_the_book", fake_ask)
    monkeypatch.setattr(nodes, "shown_answer", lambda conn, final: BOOK_ANSWER)


def test_a_question_for_the_book_pauses_again_with_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a grade: ask → the agent runs → the same pause again, with the grade and the answer."""
    conn = passages()
    passage_id = list_passages(conn)[0]["id"]
    steps: list[str] = []
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, steps)
    fake_ask_the_book(monkeypatch, steps)

    run(conn, None, ["it is easier", ASK, STOP], notes)

    assert steps == [f"write {passage_id}", f"grade {passage_id}", f"ask {ASK['ask']!r}"]
    # Pause 2, then pause 2 again: the same grade, now with the book's answer.
    assert [note["pause"] for note in notes] == ["answer", "next", "next"]
    assert notes[1]["book_answer"] is None
    assert notes[2]["shown"] == notes[1]["shown"]
    assert notes[2]["book_answer"] == BOOK_ANSWER


def test_the_books_answer_is_not_shown_again_under_the_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ask, then Next: the next turn's pause hands out no book answer."""
    conn = passages(count=2)
    steps: list[str] = []
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, steps)
    fake_ask_the_book(monkeypatch, steps)

    run(conn, None, ["answer one", ASK, NEW, "answer two", STOP], notes)

    next_pauses = [note for note in notes if note["pause"] == "next"]
    assert [note["book_answer"] is not None for note in next_pauses] == [False, True, False]


def test_an_unusable_reply_costs_the_question_not_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken LLM reply during Ask the book shows a message, and the session goes on."""
    conn = passages()
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, [])

    def broken_ask(graph: Any, context: Context, question: str) -> dict:
        raise UnusableAnswer("not JSON")

    monkeypatch.setattr(nodes, "build_agent_graph", lambda: None)
    monkeypatch.setattr(nodes, "ask_the_book", broken_ask)

    final = run(conn, None, ["it is easier", ASK, STOP], notes)

    assert notes[2]["book_answer"]["kind"] == "failed"
    assert final["stop"] is True


# --- Your feedback during the pause (M3) ---------------------------------------------


def test_your_grade_and_a_flag_are_saved_and_the_same_pause_comes_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a grade: your grade → pause again with it; a flag → pause again with it; stop."""
    conn = passages()
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, [])
    your_grade = {"stop": False, "topic": None, "grade": "incorrect"}
    a_flag = {"stop": False, "topic": None, "flag": {"reason": "ambiguous", "note": None}}

    final = run(conn, None, ["it is easier", your_grade, a_flag, STOP], notes)

    assert [note["pause"] for note in notes] == ["answer", "next", "next", "next"]
    # The fake grader said "correct"; your grade is saved and shown next to it.
    assert notes[2]["shown"]["verdict"] == "correct"
    assert notes[2]["shown"]["your_verdict"] == "incorrect"
    assert notes[3]["shown"]["flag"] == {"reason": "Ambiguous", "note": None}
    # The flag didn't undo your grade, and the state holds your final grade.
    assert notes[3]["shown"]["your_verdict"] == "incorrect"
    assert final["result"].final_verdict == "incorrect"
    assert conn.execute("SELECT your_verdict FROM marks").fetchone()[0] == "incorrect"


# --- The fixed sample (M3 concept "Measuring the grader") ------------------------------


def test_the_4th_grade_waits_for_is_this_grade_right(monkeypatch: pytest.MonkeyPatch) -> None:
    """4 turns: the 4th grade asks; your answer is saved as sampled, then the session goes on."""
    conn = passages(4)
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, [])
    # The fake grader says "correct"; answering "correct" means you agree.
    agree = {"stop": False, "topic": None, "grade": "correct"}
    turns = ["a", NEW, "b", NEW, "c", NEW, "d"]

    run(conn, None, [*turns, agree, STOP], notes)

    asks = [note["shown"]["ask_agreement"] for note in notes if note["pause"] == "next"]
    # Turns 1–3 don't ask; turn 4 asks; after your answer the same pause doesn't.
    assert asks == [False, False, False, True, False]
    mark = conn.execute("SELECT agrees, your_verdict, sampled FROM marks").fetchone()
    assert tuple(mark) == (1, None, 1)


def test_moving_on_without_answering_the_sample_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the 4th grade's pause, a reply without "grade" (here: stop) is refused."""
    conn = passages(4)
    fake_tools(monkeypatch, {}, [])
    turns = ["a", NEW, "b", NEW, "c", NEW, "d"]

    with pytest.raises(ValueError, match="answer 'Is this grade right\\?'"):
        run(conn, None, [*turns, STOP])

    assert conn.execute("SELECT COUNT(*) FROM marks").fetchone()[0] == 0


# --- Multiple choice (M3 concept "Multiple-choice questions") ---------------------------


def fake_mc_writer(monkeypatch: pytest.MonkeyPatch, steps: list[str], works: bool = True) -> None:
    """Swap the MC writer for a fake that logs each write; option 2 (position 1) is right.

    Args:
        monkeypatch: pytest's fixture.
        steps: The list it appends what it did to.
        works: False to save nothing, as when no question passes its checks.
    """

    def fake_write(conn: sqlite3.Connection, passage: sqlite3.Row) -> list[PoolQuestion]:
        steps.append(f"write mc {passage['id']}")
        if not works:
            return []
        options = [
            Option(text="A", why_wrong="not A"),
            Option(text="B", why_wrong=None),
            Option(text="C", why_wrong="not C"),
            Option(text="D", why_wrong="not D"),
        ]
        questions = [PoolQuestion("Which?", options, 1, "much easier")]
        save_mc_questions(conn, passage["id"], questions, "v")
        return questions

    monkeypatch.setattr(nodes, "write_mc_questions", fake_write)


def test_a_multiple_choice_turn_needs_no_grading_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """The options go out without the answer; the pick is graded in code, then explained."""
    conn = passages()
    steps: list[str] = []
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, steps)
    fake_mc_writer(monkeypatch, steps)

    final = run(conn, None, [2, STOP], notes, "mc")

    # No "grade" step: the LLM grader was never called.
    assert steps == [f"write mc {final['passage_id']}"]
    assert notes[0] == {
        "pause": "answer",
        "label": "New passage",
        "question": "Which?",
        "options": ["A", "B", "C", "D"],
    }
    shown = notes[1]["shown"]
    assert (shown["kind"], shown["verdict"], shown["wrong"]) == ("graded", "incorrect", ["not C"])
    assert shown["options"] == [
        {"text": "A", "why_wrong": "not A", "picked": False},
        {"text": "B", "why_wrong": None, "picked": False},
        {"text": "C", "why_wrong": "not C", "picked": True},
        {"text": "D", "why_wrong": "not D", "picked": False},
    ]
    assert (shown["grade_choices"], shown["ask_agreement"]) == ([], False)
    assert get_question(conn, final["question_id"])["used"] == 1


def test_a_mixed_session_asks_multiple_choice_third(monkeypatch: pytest.MonkeyPatch) -> None:
    """Typed, typed, mc, typed: each turn writes and grades its own kind."""
    conn = passages(count=4)
    steps: list[str] = []
    fake_tools(monkeypatch, {}, steps)
    fake_mc_writer(monkeypatch, steps)
    replies = ["a", NEW, "b", NEW, 1, NEW, "d"]
    # The 4th answer is only the 3rd typed grade, so the sample doesn't ask yet.
    run(conn, None, [*replies, STOP], None, "mixed")
    one, two, three, four = (row["id"] for row in list_passages(conn))
    assert steps == [
        f"write {one}",
        f"grade {one}",
        f"write {two}",
        f"grade {two}",
        f"write mc {three}",
        f"write {four}",
        f"grade {four}",
    ]


def test_two_failed_mc_writes_fall_back_to_a_typed_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The passage isn't skipped: it gets a typed question in the same turn."""
    conn = passages()
    steps: list[str] = []
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, steps)
    fake_mc_writer(monkeypatch, steps, works=False)

    final = run(conn, None, ["an answer", STOP], notes, "mc")

    passage_id = final["passage_id"]
    assert steps == [
        f"write mc {passage_id}",
        f"write mc {passage_id}",
        f"write {passage_id}",
        f"grade {passage_id}",
    ]
    assert notes[0] == {"pause": "answer", "label": "New passage", "question": "Why?"}
    assert skipped_passage_ids(conn) == set()


def test_a_multiple_choice_question_can_be_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    """The flag is saved, and the same pause comes back with the options still explained."""
    conn = passages()
    notes: list[dict] = []
    fake_tools(monkeypatch, {}, [])
    fake_mc_writer(monkeypatch, [])
    flag = {"stop": False, "topic": None, "flag": {"reason": "incorrect", "note": None}}
    run(conn, None, [0, flag, STOP], notes, "mc")
    assert notes[2]["shown"]["flag"] == {"reason": "Incorrect", "note": None}
    assert notes[2]["shown"]["options"] == notes[1]["shown"]["options"]


# --- Scheduling (M4 concept "Scheduling with FSRS") ----------------------------------------


def ratings(conn: sqlite3.Connection, passage_id: int) -> list[str]:
    """Read the ratings FSRS was given for one passage, oldest first."""
    return [row["rating"] for row in list_reviews(conn, passage_id)]


def test_next_and_stop_both_schedule_the_passage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two turns, the first left with Next and the second with Stop: both passages get a date."""
    conn = passages(count=2)
    fake_tools(monkeypatch, {}, [])
    run(conn, None, ["answer one", NEW, "answer two", STOP])
    # The fake grader says "correct" to everything.
    assert [ratings(conn, row["id"]) for row in list_passages(conn)] == [["Good"], ["Good"]]


def test_your_corrected_grade_is_the_one_scheduled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tutor says "correct", you say "incorrect", then Next: FSRS is told Again."""
    conn = passages(count=2)
    fake_tools(monkeypatch, {}, [])
    your_grade = {"stop": False, "topic": None, "grade": "incorrect"}
    run(conn, None, ["answer one", your_grade, NEW, "answer two", STOP])
    first, second = (row["id"] for row in list_passages(conn))
    assert (ratings(conn, first), ratings(conn, second)) == (["Again"], ["Good"])


def test_a_flagged_question_gives_no_rating_but_the_passage_stays_due(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flag, then Stop: no line in the log, and a card that's due from the day you answered."""
    conn = passages()
    fake_tools(monkeypatch, {}, [])
    a_flag = {"stop": False, "topic": None, "flag": {"reason": "ambiguous", "note": None}}
    final = run(conn, None, ["an answer", a_flag, STOP])
    assert ratings(conn, final["passage_id"]) == []
    day = answered_on(get_attempt(conn, final["result"].attempt_id))
    assert get_card(conn, final["passage_id"])["due"] == utc_text(day)


def test_an_answer_left_in_a_closed_tab_is_scheduled_by_the_next_days_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Day 1: answered, then the tab is closed. Day 2: a new session schedules it, dated day 1."""
    conn = passages(count=2)
    first = list_passages(conn)[0]["id"]
    fake_tools(monkeypatch, {}, [])
    graph = build_graph()

    def start(session_id: str, days_later: int) -> tuple[dict, Context]:
        """Start a session whose clock runs some days ahead of the real one."""
        context = Context(
            conn, session_id, clock=lambda: datetime.now(UTC) + timedelta(days=days_later)
        )
        config = {"configurable": {"thread_id": session_id}}
        graph.invoke({"button": "new"}, config, context=context)
        return config, context

    config, context = start("closed tab", 0)
    graph.invoke(Command(resume="an answer"), config, context=context)
    # The grade is on the screen, and Next is never pressed. A second session
    # on the same day leaves it alone.
    start("another tab", 0)
    assert get_card(conn, first) is None

    start("the next day", 1)
    [review] = list_reviews(conn, first)
    assert review["rating"] == "Good"
    assert review["reviewed_at"] == utc_text(answered_on(get_attempt(conn, review["attempt_id"])))


# --- New and Review (M4 concept "New and Review") -------------------------------------------


RANDOM_RUNS = 2
"""How many runs of random clicks the last test makes: 45 sessions each. Every
click takes LangGraph about 10 ms, so more runs would slow the suite down."""


class FakeDays:
    """A clock a test can move, and the fake LLM tools that go by it.

    The nodes read the time from the ``Context``'s clock, but SQLite stamps
    each attempt with the real time. So the fake grader writes the fake time
    into the attempt, and every part of the loop sees the same day.

    Attributes:
        now: The fake time.
        verdicts: What the fake grader says, one per answer; "correct" once
            the list is empty.
        asked: One ``(study day, passage id, question id)`` per graded answer.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, conn: sqlite3.Connection) -> None:
        """Swap the writer and the grader for fakes, and start the clock.

        Args:
            monkeypatch: pytest's fixture.
            conn: The database.
        """
        self.conn = conn
        self.now = datetime(2027, 1, 4, 12, tzinfo=UTC)
        self.verdicts: list[str] = []
        self.asked: list[tuple[datetime, int, int]] = []
        monkeypatch.setattr(nodes, "write_questions", self.write)
        monkeypatch.setattr(nodes, "grade_answer", self.grade)

    def write(self, conn: sqlite3.Connection, passage: sqlite3.Row) -> list[Any]:
        """Write a pool of 2 questions."""
        questions = [
            SimpleNamespace(question=text, key_points=[], quote="much easier")
            for text in ("Why?", "How?")
        ]
        save_questions(conn, passage["id"], questions, "v")
        return questions

    def grade(
        self, conn: sqlite3.Connection, question: sqlite3.Row, answer: str, session_id: str | None
    ) -> GradedAnswer:
        """Grade an answer, saving the attempt at the fake time."""
        verdict = self.verdicts.pop(0) if self.verdicts else "correct"
        # None stands for a grade whose quotes failed: "no support".
        grade = GRADE.model_copy(update={"verdict": verdict or "correct"})
        attempt_id = save_attempt(
            conn, question["id"], session_id, answer, answer, grade, bool(verdict), "v", "m", "s"
        )
        conn.execute(
            "UPDATE attempts SET created_at = ? WHERE id = ?",
            (f"{self.now:%Y-%m-%d %H:%M:%S}", attempt_id),
        )
        conn.commit()
        self.asked.append((study_day(self.now), question["passage_id"], question["id"]))
        return GradedAnswer(attempt_id, grade, supported=bool(verdict), reused=False)

    def session(self, name: str) -> "FakeSession":
        """Make a session of the given name (its thread id) that runs on this clock."""
        return FakeSession(Context(self.conn, name, clock=lambda: self.now))


class FakeSession:
    """One study session, driven one reply at a time, as the page does it."""

    def __init__(self, context: Context) -> None:
        """Build the session's graph.

        Args:
            context: Holds the database, the session's id and the fake clock.
        """
        self.graph = build_graph()
        self.context = context
        self.config = {"configurable": {"thread_id": context.session_id}}

    def send(self, graph_input: Any) -> dict | None:
        """Start (a dict) or resume (a Command) the graph, and return the next pause's note."""
        result = self.graph.invoke(graph_input, self.config, context=self.context)
        return result["__interrupt__"][0].value if "__interrupt__" in result else None

    def reply(self, reply: Any) -> dict | None:
        """Answer the pause it's at."""
        return self.send(Command(resume=reply))


def test_review_asks_the_due_passages_oldest_first_with_the_right_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three passages studied on one day come back as they fall due, each with a new question."""
    conn = passages(count=4)
    one, two, three, _four = (row["id"] for row in list_passages(conn))
    days = FakeDays(monkeypatch, conn)
    # Leave the grading report's sample out: it would interrupt the 4th grade.
    monkeypatch.setattr(nodes, "is_sampled", lambda *_: False)
    # FSRS brings "correct" back after 2 days and "incorrect" after 1.
    days.verdicts = ["correct", "incorrect", "correct"]
    first_day = days.session("day 1")
    first_day.send({"button": "new"})
    for reply in ("a", NEW, "b", NEW, "c"):
        note = first_day.reply(reply)
    # All three were asked today, so none is waiting.
    assert note["counts"] == {"new": 1, "reviews": 0}
    first_day.reply(STOP)

    days.now += timedelta(days=5)
    later = days.session("day 6")
    note = later.send({"button": "review"})
    assert (note["label"], note["question"]) == ("Review", "How?")
    waiting = []
    for reply in ("a", REVIEW, "b", REVIEW, "c"):
        note = later.reply(reply)
        if note["pause"] == "next":
            waiting.append(note["counts"]["reviews"])

    assert [passage for _day, passage, _question in days.asked[3:]] == [two, one, three]
    assert waiting == [2, 1, 0]
    # Six answers, six different questions.
    assert len({question for _day, _passage, question in days.asked}) == 6
    # Nothing left: it says when the next one is due, and the session goes on.
    note = later.reply(REVIEW)
    assert note["shown"]["kind"] == "nothing_to_ask"
    assert note["shown"]["message"].startswith("No reviews are waiting. The next one is due on ")


def test_a_skipped_review_moves_on_to_the_next_review(monkeypatch: pytest.MonkeyPatch) -> None:
    """The oldest review's refill fails twice: Review picks again, not New passage."""
    conn = passages(count=3)
    one, two, _three = (row["id"] for row in list_passages(conn))
    days = FakeDays(monkeypatch, conn)
    session = days.session("day 1")
    session.send({"button": "new"})
    for reply in ("a", NEW, "b", STOP):
        session.reply(reply)
    # Use up passage 1's pool, and let no refill work.
    conn.execute("UPDATE questions SET used = 1 WHERE passage_id = ?", (one,))
    monkeypatch.setattr(nodes, "write_questions", lambda *_: [])

    days.now += timedelta(days=5)
    later = days.session("day 6")
    assert later.send({"button": "review"})["label"] == "Review"
    later.reply("an answer")

    assert days.asked[-1][1] == two
    assert skipped_passage_ids(conn) == {one}


def test_clicking_at_random_loses_no_passage_and_asks_none_twice_in_a_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Months of random clicks, answers, flags, closed tabs and breaks, checked at every step.

    The test keeps its own simple record of what was asked on which day, and
    checks the tutor against it: what each button picks, its number, the line
    above the question, and that every passage still has a way to come back.
    ``random.Random(seed)`` gives the same clicks on every run, so a failure
    can be repeated.
    """
    seen: Counter[str] = Counter()
    for seed in range(RANDOM_RUNS):
        rng = random.Random(seed)
        # FSRS shifts longer gaps with Python's shared random numbers.
        random.seed(seed)
        # Many passages let reviews pile up past 20; few run out, so that both
        # buttons end up with nothing to ask.
        conn = passages(count=45 if seed % 2 == 0 else 8)
        all_ids = {row["id"] for row in list_passages(conn)}
        days = FakeDays(monkeypatch, conn)
        write = days.write
        # A write fails now and then; two in a row skip the passage.
        monkeypatch.setattr(
            nodes,
            "write_questions",
            lambda conn, passage, rng=rng, write=write: (
                [] if rng.random() < 0.2 else write(conn, passage)
            ),
        )
        monkeypatch.setattr(
            nodes, "search", lambda conn, _query, rng=rng: _random_results(conn, rng)
        )
        for number in range(45):
            _random_session(days, rng, f"seed {seed}, session {number}", all_ids, seen)
            # Usually the next day or so; sometimes a break of weeks.
            break_hours = rng.randint(300, 900) if rng.random() < 0.15 else rng.randint(2, 40)
            days.now += timedelta(hours=break_hours)

        # No passage twice in a study day, and no question twice at all.
        pairs = [(day, passage) for day, passage, _question in days.asked]
        questions = [question for _day, _passage, question in days.asked]
        assert len(set(pairs)) == len(pairs)
        assert len(set(questions)) == len(questions)
        # Nothing is lost: far in the future, after the catching up that
        # starts a session, every studied passage is waiting for review.
        days.now += timedelta(days=36500)
        days.session(f"seed {seed}, the end").send({"button": "review"})
        studied = {passage for _day, passage, _question in days.asked}
        skipped = skipped_passage_ids(conn)
        assert set(waiting_reviews(conn, days.now)) == studied - skipped
        seen["skipped"] += len(skipped)
    # The clicks really did reach every case, so none of the checks was empty.
    for case in (
        "new", "review", "topic", "review owed", "no review waiting", "no new passage",
        "nothing new on the topic", "skipped", "flagged", "closed tab",
    ):  # fmt: skip
        assert seen[case] > 0, f"the random clicks never reached: {case}"


def _random_results(conn: sqlite3.Connection, rng: random.Random) -> list[tuple[float, Any]]:
    """Stand in for ``search()``: up to 3 passages picked at random, as (score, passage) pairs."""
    return [(0.8, row) for row in rng.sample(list_passages(conn), rng.randint(0, 3))]


def _random_session(
    days: FakeDays, rng: random.Random, name: str, all_ids: set[int], seen: Counter[str]
) -> None:
    """Run one session of random clicks, checking the tutor after each one.

    Args:
        days: The clock, the database and the record of what was asked.
        rng: Where the random choices come from.
        name: The session's id.
        all_ids: Every passage's id.
        seen: Counts the cases that came up, for the caller to check.
    """
    conn = days.conn
    session = days.session(name)

    def asked_before() -> set[int]:
        return {passage for _day, passage, _question in days.asked}

    def today() -> set[int]:
        now_day = study_day(days.now)
        return {passage for day, passage, _question in days.asked if day == now_day}

    def waiting() -> list[int]:
        now_text, done = utc_text(study_day(days.now)), today()
        # Sorted here, not trusting the order it came in: by date, then book order.
        dates = sorted((row["due"], row["passage_id"]) for row in list_due_dates(conn))
        return [passage for due, passage in dates if due <= now_text and passage not in done]

    def new_left() -> set[int]:
        return all_ids - asked_before() - skipped_passage_ids(conn)

    choice = _random_choice(rng)
    note = session.send(choice)
    for _turn in range(rng.randint(1, 9)):
        # After every start and every turn, each passage is new, skipped,
        # scheduled, or was only just asked.
        scheduled = {row["passage_id"] for row in list_due_dates(conn)}
        assert all_ids == new_left() | skipped_passage_ids(conn) | scheduled | today()
        button = choice.get("button")
        if note["pause"] == "next":
            # Nothing to ask, so what was asked for really is empty.
            assert note["shown"]["kind"] == "nothing_to_ask"
            if button == "new":
                assert not new_left()
                seen["no new passage"] += 1
            elif button == "review":
                assert not waiting()
                seen["no review waiting"] += 1
            elif "Nothing new on" in note["shown"]["message"]:
                seen["nothing new on the topic"] += 1
        else:
            passage = session.graph.get_state(session.config).values["passage_id"]
            assert passage not in today()
            is_new = passage not in asked_before()
            assert note["label"].startswith("New passage" if is_new else "Review")
            if button == "review":
                assert passage == waiting()[0]
            elif button == "new":
                now_day = study_day(days.now)
                first_studies = today() - {p for day, p, _q in days.asked if day != now_day}
                reviews = today() - first_studies
                owed = len(waiting()) > ALTERNATE_ABOVE and len(first_studies) > len(reviews)
                assert passage == (waiting()[0] if owed else min(new_left()))
                assert ("so every second question is one" in note["label"]) == owed
                seen["review owed"] += owed
            seen[button or "topic"] += 1
            if rng.random() < 0.05:
                seen["closed tab"] += 1
                return  # closed before answering
            days.now += timedelta(minutes=3)
            days.verdicts = [rng.choice(["correct", "partly correct", "incorrect", None])]
            note = session.reply("an answer")
            if note["shown"].get("ask_agreement"):
                note = session.reply({"stop": False, "topic": None, "grade": "correct"})
            if rng.random() < 0.15:
                flag = {"reason": "ambiguous", "note": None}
                note = session.reply({"stop": False, "topic": None, "flag": flag})
                seen["flagged"] += 1
        assert note["counts"] == {"new": len(new_left()), "reviews": len(waiting())}
        if rng.random() < 0.1:
            seen["closed tab"] += 1
            return  # closed with the grade still on the screen
        choice = _random_choice(rng)
        note = session.reply({"stop": False, "topic": None, **choice})
    if note["pause"] == "next":
        session.reply(STOP)


def _random_choice(rng: random.Random) -> dict[str, str]:
    """Pick what to study next: mostly the buttons, sometimes a typed topic."""
    return rng.choice(
        [{"button": "new"}, {"button": "new"}, {"button": "review"}, {"topic": "any topic"}]
    )
