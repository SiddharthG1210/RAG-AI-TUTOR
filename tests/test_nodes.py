"""Tests for ``tutor.graph.nodes``: each step of a study turn, called on its own.

A node is a plain function, so a test can call it directly with a state dict
and a ``Runtime`` holding our ``Context``, exactly as LangGraph would. No
request ever reaches Groq: ``monkeypatch`` swaps the two tools that call the
LLM (``write_questions`` and ``grade_answer``) and ``search`` (which would load
the embedding model) for fakes, inside ``tutor.graph.nodes`` only. The
database is in memory.

The two pausing nodes (``ask`` and ``wait_for_next``) call ``interrupt()``,
which only works inside a running graph, so ``tests/test_build.py`` tests
them through the compiled graph.

No node prints (M1 concept "API and UI"): ``show`` and ``not_covered`` return
what to show as ``shown``, so these tests check the dict they return.
"""

import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.runtime import Runtime

from tutor.db import (
    connect,
    get_card,
    get_question,
    list_passages,
    list_questions,
    save_attempt,
    save_chapter,
    save_questions,
    save_skip,
)
from tutor.grading import Grade, GradedAnswer
from tutor.graph import nodes
from tutor.graph.nodes import (
    catch_up,
    grade,
    not_covered,
    pick_passage,
    pick_question,
    save_feedback,
    schedule,
    show,
    skip_passage,
)
from tutor.graph.state import Context
from tutor.ingest.pdf import Paragraph, Topic
from tutor.llm import FreeLimitReached, UnusableAnswer

GRADE = Grade(
    quotes=["much easier"],
    missing=["a firm label is hard to optimize"],
    wrong=[],
    extras=["softmax turns scores into probabilities"],
    verdict="partly correct",
)

SESSION = "session-1"
"""The session id every test's Context carries."""


def a_question(text: str) -> SimpleNamespace:
    """Build something shaped like a ``Question``, for ``save_questions()``.

    Args:
        text: The question.

    Returns:
        An object with question, key_points and quote.
    """
    return SimpleNamespace(question=text, key_points=["a point"], quote="much easier")


def setup() -> tuple[sqlite3.Connection, Runtime[Context], list[int]]:
    """Make an in-memory database with two passages of 1.3.1.2 Classification.

    Returns:
        The connection, a Runtime carrying it (what LangGraph hands each
        node), and the two passages' ids in book order.
    """
    conn = connect(":memory:")
    topic = Topic("1.3.1.2", "Classification", 4, 49, "9")
    passages = [
        [Paragraph("1.3.1.2", 49, "9", "First passage …", 49, "9")],
        [Paragraph("1.3.1.2", 50, "10", "It is much easier …", 51, "11")],
    ]
    save_chapter(conn, [topic], {"1.3.1.2": passages})
    ids = [row["id"] for row in list_passages(conn)]
    return conn, Runtime(context=Context(conn=conn, session_id=SESSION)), ids


def test_you_choose_picks_the_next_new_passage() -> None:
    """With no topic, the first passage in book order is picked, and its write tries start at 0."""
    _conn, runtime, ids = setup()
    assert pick_passage({"topic": None}, runtime) == {
        "passage_id": ids[0],
        "write_tries": 0,
        "nothing_new": False,
        # No answer type given: a typed turn, as before multiple choice.
        "turn_type": "typed",
    }


def test_you_choose_passes_over_a_skipped_passage() -> None:
    """A skipped passage is never new again, so "You choose" moves on to the next one."""
    conn, runtime, ids = setup()
    save_skip(conn, ids[0], "no question passed")
    assert pick_passage({"topic": None}, runtime)["passage_id"] == ids[1]


def test_a_typed_topic_picks_the_best_search_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first (best) pair search() returns is picked; the topic is passed on."""
    conn, runtime, ids = setup()
    second = list_passages(conn)[1]
    asked: list[str] = []

    def fake_search(_conn: sqlite3.Connection, query: str) -> list[tuple[float, Any]]:
        asked.append(query)
        return [(0.8, second)]

    monkeypatch.setattr(nodes, "search", fake_search)
    assert pick_passage({"topic": "classification"}, runtime) == {
        "passage_id": ids[1],
        "write_tries": 0,
        "nothing_new": False,
        # No answer type given: a typed turn, as before multiple choice.
        "turn_type": "typed",
    }
    assert asked == ["classification"]


def test_a_typed_topic_passes_over_a_skipped_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the best match is skipped, the next best one is picked."""
    conn, runtime, ids = setup()
    first, second = list_passages(conn)
    save_skip(conn, ids[0], "no question passed")
    monkeypatch.setattr(nodes, "search", lambda _conn, _query: [(0.9, first), (0.8, second)])
    assert pick_passage({"topic": "classification"}, runtime)["passage_id"] == ids[1]


def test_a_typed_topic_passes_over_a_passage_asked_this_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typing the same topic again in a session moves on to the next-best passage.

    An answer in another session doesn't count: that passage can come back.
    """
    conn, runtime, ids = setup()
    first, second = list_passages(conn)
    save_questions(conn, ids[0], [a_question("Why?")], "v")
    question_id = list(conn.execute("SELECT id FROM questions"))[0]["id"]
    monkeypatch.setattr(nodes, "search", lambda _conn, _query: [(0.9, first), (0.8, second)])

    def answered_in(session_id: str) -> None:
        save_attempt(conn, question_id, session_id, "a", "a", GRADE, True, "v", "m", "s")

    answered_in("another session")
    assert pick_passage({"topic": "classification"}, runtime)["passage_id"] == ids[0]
    answered_in(SESSION)
    assert pick_passage({"topic": "classification"}, runtime)["passage_id"] == ids[1]


@pytest.mark.parametrize(
    "skip_both", [False, True], ids=["nothing close", "all close ones skipped"]
)
def test_no_passage_for_a_typed_topic_records_none(
    monkeypatch: pytest.MonkeyPatch, skip_both: bool
) -> None:
    """No passage close enough (or only skipped ones): passage_id is None, for routing."""
    conn, runtime, ids = setup()
    results: list[tuple[float, Any]] = []
    if skip_both:
        for passage_id in ids:
            save_skip(conn, passage_id, "no question passed")
        results = [(0.9, row) for row in list_passages(conn)]
    monkeypatch.setattr(nodes, "search", lambda _conn, _query: results)
    # Close passages that were all left out mean "nothing new", not "not covered".
    assert pick_passage({"topic": "pizza recipes"}, runtime) == {
        "passage_id": None,
        "write_tries": 0,
        "nothing_new": skip_both,
        # No answer type given: a typed turn, as before multiple choice.
        "turn_type": "typed",
    }


def test_a_question_from_the_pool_needs_no_llm_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A full pool: the oldest unused question is picked; nothing is written or counted."""
    conn, runtime, ids = setup()
    save_questions(conn, ids[0], [a_question("First?"), a_question("Second?")], "v")
    monkeypatch.setattr(nodes, "write_questions", lambda *_: pytest.fail("no LLM call expected"))
    result = pick_question({"passage_id": ids[0], "write_tries": 0}, runtime)
    assert get_question(conn, result["question_id"])["text"] == "First?"
    assert result["write_tries"] == 0


def test_an_empty_pool_is_written_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty pool calls write_questions() once, counts the try, then picks from what it saved."""
    conn, runtime, ids = setup()
    written: list[int] = []

    def fake_write(conn: sqlite3.Connection, passage: sqlite3.Row) -> list[Any]:
        # Like the real one: save the questions that passed, return them.
        written.append(passage["id"])
        questions = [a_question("Why?")]
        save_questions(conn, passage["id"], questions, "v")
        return questions

    monkeypatch.setattr(nodes, "write_questions", fake_write)
    result = pick_question({"passage_id": ids[1], "write_tries": 0}, runtime)
    assert written == [ids[1]]
    assert get_question(conn, result["question_id"])["text"] == "Why?"
    assert result["write_tries"] == 1


def test_no_question_passing_its_quote_check_records_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When write_questions() saves nothing, question_id is None and the try is counted."""
    _conn, runtime, ids = setup()
    monkeypatch.setattr(nodes, "write_questions", lambda *_: [])
    assert pick_question({"passage_id": ids[0], "write_tries": 1}, runtime) == {
        "question_id": None,
        "write_tries": 2,
    }


def test_an_unusable_llm_answer_counts_as_a_failed_try(monkeypatch: pytest.MonkeyPatch) -> None:
    """UnusableAnswer (e.g. 2 questions instead of 3) is caught: a failed try, not a crash."""
    _conn, runtime, ids = setup()

    def broken_write(_conn: sqlite3.Connection, _passage: sqlite3.Row) -> list[Any]:
        raise UnusableAnswer("The questions answer broke a rule: 2 questions")

    monkeypatch.setattr(nodes, "write_questions", broken_write)
    assert pick_question({"passage_id": ids[0], "write_tries": 0}, runtime) == {
        "question_id": None,
        "write_tries": 1,
    }


def test_the_free_limit_still_stops_the_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only an unusable answer counts as a failed try; FreeLimitReached goes on to the starter."""
    _conn, runtime, ids = setup()

    def limited_write(_conn: sqlite3.Connection, _passage: sqlite3.Row) -> list[Any]:
        raise FreeLimitReached("free limit")

    monkeypatch.setattr(nodes, "write_questions", limited_write)
    with pytest.raises(FreeLimitReached):
        pick_question({"passage_id": ids[0], "write_tries": 0}, runtime)


def test_grade_grades_then_marks_the_question_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """grade_answer() gets the question row and the answer; afterwards the question is used."""
    conn, runtime, ids = setup()
    save_questions(conn, ids[0], [a_question("Why?")], "v")
    question_id = list(conn.execute("SELECT id FROM questions"))[0]["id"]
    result = GradedAnswer(attempt_id=1, grade=GRADE, supported=True, reused=False)
    calls: list[tuple[int, str, str | None]] = []

    def fake_grade(
        _conn: sqlite3.Connection, question: sqlite3.Row, answer: str, session_id: str | None
    ) -> GradedAnswer:
        # The question isn't marked used yet while it's being graded.
        assert question["used"] == 0
        calls.append((question["id"], answer, session_id))
        return result

    monkeypatch.setattr(nodes, "grade_answer", fake_grade)
    assert grade({"question_id": question_id, "answer": "an answer"}, runtime) == {"result": result}
    # The session id goes along, to be saved with the attempt.
    assert calls == [(question_id, "an answer", SESSION)]
    assert get_question(conn, question_id)["used"] == 1


def test_show_packs_the_grade_and_the_passage_with_its_pages(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A supported grade: the verdict, every list, and the passage with its page range."""
    conn, runtime, ids = setup()
    # A real attempt: show asks the attempts table whether it's in the sample.
    save_questions(conn, ids[1], [a_question("Why?")], "v")
    question_id = conn.execute("SELECT id FROM questions").fetchone()["id"]
    attempt_id = save_attempt(conn, question_id, SESSION, "a", "a", GRADE, True, "v", "m", "s")
    result = GradedAnswer(attempt_id, grade=GRADE, supported=True, reused=False)
    state = {"passage_id": ids[1], "question_id": question_id, "result": result}
    assert show(state, runtime) == {
        "shown": {
            "kind": "graded",
            "verdict": "partly correct",
            "reused": False,
            "missing": ["a firm label is hard to optimize"],
            "wrong": [],
            "extras": ["softmax turns scores into probabilities"],
            "quotes": ["much easier"],
            # No feedback yet: the picker offers the two other verdicts.
            "your_verdict": None,
            "grade_choices": ["correct", "incorrect"],
            "flag": None,
            # The 1st supported grade: not in the sample (every 4th is).
            "ask_agreement": False,
            "passage": {
                "section": "1.3.1.2 Classification",
                "pages": "10–11",
                "text": "It is much easier …",
            },
        }
    }
    # Nothing is printed: in the web server it would never reach the page.
    assert capsys.readouterr().out == ""


def test_show_an_unsupported_grade_packs_the_message_instead() -> None:
    """An unsupported grade isn't packed; PLAN.md's message is, and the passage still is."""
    conn, runtime, ids = setup()
    # A real question: show reads its type (typed or multiple choice).
    save_questions(conn, ids[0], [a_question("Why?")], "v")
    question_id = conn.execute("SELECT id FROM questions").fetchone()["id"]
    result = GradedAnswer(attempt_id=1, grade=GRADE, supported=False, reused=False)
    state = {"passage_id": ids[0], "question_id": question_id, "result": result}
    shown = show(state, runtime)["shown"]
    assert shown == {
        "kind": "no_support",
        "message": "I couldn't find support for this grade.",
        # No tutor grade is in force, so you can give any of the three.
        "your_verdict": None,
        "grade_choices": ["correct", "partly correct", "incorrect"],
        "flag": None,
        # An unsupported grade is never in the sample.
        "ask_agreement": False,
        # A passage on one page shows that one page number.
        "passage": {"section": "1.3.1.2 Classification", "pages": "9", "text": "First passage …"},
    }


def test_not_covered_says_so_with_the_topic() -> None:
    """Nothing close: PLAN.md's fallback message, naming what you typed, and no passage."""
    _conn, runtime, _ids = setup()
    assert not_covered({"topic": "pizza recipes", "nothing_new": False}, runtime) == {
        "shown": {
            "kind": "not_covered",
            "message": "The material doesn't cover this: 'pizza recipes'.",
        }
    }


def test_not_covered_says_when_there_is_nothing_new() -> None:
    """Close passages, all asked this session: it says that, not "doesn't cover this"."""
    _conn, runtime, _ids = setup()
    message = not_covered({"topic": "classification", "nothing_new": True}, runtime)["shown"][
        "message"
    ]
    assert "Nothing new on 'classification' this session" in message
    assert "doesn't cover" not in message


def test_skip_passage_saves_the_skip(caplog: pytest.LogCaptureFixture) -> None:
    """The skip lands in the database, so neither picker chooses the passage again.

    It's logged as a warning (``caplog`` is pytest's catcher for log lines),
    not shown on the page.
    """
    conn, runtime, ids = setup()
    assert skip_passage({"passage_id": ids[0]}, runtime) == {}
    row = conn.execute("SELECT passage_id, reason FROM skipped_passages").fetchone()
    assert tuple(row) == (ids[0], "no question passed its quote check in 2 tries")
    assert f"Skipping passage {ids[0]}" in caplog.text


# --- Your feedback (M3 concept "Capturing your feedback") ------------------------------


def graded_turn() -> tuple[sqlite3.Connection, Runtime[Context], dict]:
    """Make a database with one graded turn, and the state as the pause after it holds it.

    Returns:
        The connection, the Runtime, and the state: the passage, the
        question, the ``GradedAnswer`` (the tutor said "partly correct") and
        the ``shown`` that ``show`` packed.
    """
    conn, runtime, ids = setup()
    save_questions(conn, ids[1], [a_question("Why?")], "v")
    question_id = conn.execute("SELECT id FROM questions").fetchone()["id"]
    attempt_id = save_attempt(conn, question_id, SESSION, "a", "a", GRADE, True, "v", "m", "s")
    result = GradedAnswer(attempt_id, GRADE, supported=True, reused=False)
    state = {"passage_id": ids[1], "question_id": question_id, "result": result}
    state["shown"] = show(state, runtime)["shown"]
    return conn, runtime, state


def test_save_feedback_saves_your_grade_and_shows_it() -> None:
    """Grade is wrong → correct: the mark is saved, and result and shown carry your grade."""
    conn, runtime, state = graded_turn()

    update = save_feedback({**state, "feedback": {"grade": "correct"}}, runtime)

    mark = conn.execute("SELECT agrees, your_verdict FROM marks").fetchone()
    assert (mark["agrees"], mark["your_verdict"]) == (0, "correct")
    assert update["result"].your_verdict == "correct"
    assert update["result"].final_verdict == "correct"
    assert update["shown"]["your_verdict"] == "correct"
    # The tutor's verdict stays on screen, and is back in the picker.
    assert update["shown"]["verdict"] == "partly correct"
    assert update["shown"]["grade_choices"] == ["partly correct", "incorrect"]
    # Cleared, so the next pause doesn't save it twice.
    assert update["feedback"] is None


def test_save_feedback_flags_the_question_and_shows_the_reason() -> None:
    """Flag → ambiguous with a note: saved on the question, shown by its label; grade unchanged."""
    conn, runtime, state = graded_turn()
    feedback = {"flag": {"reason": "ambiguous", "note": "two readings"}}

    update = save_feedback({**state, "feedback": feedback}, runtime)

    row = conn.execute("SELECT question_id, reason, note FROM flags").fetchone()
    assert tuple(row) == (state["question_id"], "ambiguous", "two readings")
    assert update["shown"]["flag"] == {"reason": "Ambiguous", "note": "two readings"}
    assert update["result"] == state["result"]


def test_save_feedback_refuses_a_turn_with_no_grade() -> None:
    """After "doesn't cover this", result is the last turn's: saving would mark the wrong one."""
    _conn, runtime, state = graded_turn()
    shown = {"kind": "not_covered", "message": "…"}

    with pytest.raises(ValueError, match="no grade"):
        save_feedback({**state, "shown": shown, "feedback": {"grade": "correct"}}, runtime)


# --- The fixed sample (M3 concept "Measuring the grader") ------------------------------


def fourth_grade() -> tuple[sqlite3.Connection, Runtime[Context], dict]:
    """Make a database with 4 supported attempts, and the state of the turn graded 4th.

    Returns:
        The connection, the Runtime, and the state after ``show``: the 4th
        supported grade is in the fixed sample.
    """
    conn, runtime, ids = setup()
    save_questions(conn, ids[1], [a_question("Why?")], "v")
    question_id = conn.execute("SELECT id FROM questions").fetchone()["id"]
    for number in range(4):
        answer = f"answer {number}"
        attempt_id = save_attempt(
            conn, question_id, SESSION, answer, answer, GRADE, True, "v", "m", "s"
        )
    result = GradedAnswer(attempt_id, GRADE, supported=True, reused=False)
    state = {"passage_id": ids[1], "question_id": question_id, "result": result}
    state["shown"] = show(state, runtime)["shown"]
    return conn, runtime, state


def test_show_asks_is_this_grade_right_on_the_4th_grade() -> None:
    """The 4th supported grade: shown says to ask (graded_turn()'s 1st grade said not to)."""
    _conn, _runtime, state = fourth_grade()
    assert state["shown"]["ask_agreement"] is True


def test_save_feedback_saves_the_samples_answer_as_sampled_and_stops_asking() -> None:
    """Yes (the tutor's verdict) → an agreeing sampled mark; the ask is off once saved."""
    conn, runtime, state = fourth_grade()

    update = save_feedback({**state, "feedback": {"grade": "partly correct"}}, runtime)

    mark = conn.execute("SELECT agrees, your_verdict, sampled FROM marks").fetchone()
    assert tuple(mark) == (1, None, 1)
    assert update["shown"]["ask_agreement"] is False
    # Agreeing leaves the tutor's grade standing.
    assert update["result"].final_verdict == "partly correct"


def test_after_the_samples_answer_a_grade_is_grade_is_wrong_and_stays_sampled() -> None:
    """Changing your mind later updates the same mark, which stays in the sample."""
    conn, runtime, state = fourth_grade()
    answered = save_feedback({**state, "feedback": {"grade": "partly correct"}}, runtime)

    save_feedback({**state, **answered, "feedback": {"grade": "incorrect"}}, runtime)

    mark = conn.execute("SELECT agrees, your_verdict, sampled FROM marks").fetchone()
    assert tuple(mark) == (0, "incorrect", 1)


# --- Scheduling (M4 concept "Scheduling with FSRS") ----------------------------------------


def a_graded_answer(conn: sqlite3.Connection, passage_id: int) -> GradedAnswer:
    """Save a question on a passage and a graded answer to it, as ``grade`` leaves them.

    Args:
        conn: The database.
        passage_id: The passage.

    Returns:
        The turn's result.
    """
    save_questions(conn, passage_id, [a_question("Why?")], "v")
    question_id = list_questions(conn, passage_id)[-1]["id"]
    attempt_id = save_attempt(conn, question_id, SESSION, "a", "a", GRADE, True, "v", "m", "s")
    return GradedAnswer(attempt_id, GRADE, supported=True, reused=False)


@pytest.mark.parametrize(
    ("kind", "has_card"), [("graded", True), ("no_support", True), ("not_covered", False)]
)
def test_schedule_only_counts_a_turn_that_had_a_question(kind: str, has_card: bool) -> None:
    """After a topic the material doesn't cover, ``result`` is the turn before's: hands off."""
    conn, runtime, ids = setup()
    result = a_graded_answer(conn, ids[0])
    assert schedule({"shown": {"kind": kind}, "result": result}, runtime) == {}
    assert (get_card(conn, ids[0]) is not None) == has_card


def test_catch_up_goes_by_the_contexts_clock() -> None:
    """Today it leaves today's answer alone; with the clock a day ahead, it schedules it."""
    conn, runtime, ids = setup()
    a_graded_answer(conn, ids[0])
    assert catch_up({}, runtime) == {}
    assert get_card(conn, ids[0]) is None
    tomorrow = Context(conn, SESSION, clock=lambda: datetime.now(UTC) + timedelta(days=1))
    catch_up({}, Runtime(context=tomorrow))
    assert get_card(conn, ids[0]) is not None
