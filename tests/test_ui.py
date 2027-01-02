"""Tests for ``tutor.api.ui``: what each click would put on screen, checked without a browser.

The handlers (``on_study``, ``on_submit``, ``on_ask``, ``on_stop``) return a ``Screen``
of plain values, so a test calls them like a click would and checks the
screen. They drive a real graph over a database file in ``tmp_path``, whose
one passage already has a question, with the grading tool swapped for a fake:
no request reaches Groq. ``tests/test_main.py`` checks the page is served.
"""

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from tutor.api.ui import (
    FREE_LIMIT,
    SESSION_ENDED,
    SESSION_LOST,
    Screen,
    book_answer_markdown,
    on_ask,
    on_feedback,
    on_report,
    on_stop,
    on_study,
    on_submit,
    report_markdown,
    result_markdown,
    screen_after,
    start_screen,
)
from tutor.db import (
    connect,
    list_passages,
    save_attempt,
    save_chapter,
    save_mc_questions,
    save_questions,
)
from tutor.grading import Grade, GradedAnswer
from tutor.graph import nodes
from tutor.graph.build import build_graph
from tutor.ingest.pdf import Paragraph, Topic
from tutor.llm import FreeLimitReached
from tutor.mc import Option, PoolQuestion
from tutor.report import Report

GRADE = Grade(quotes=["much easier"], missing=[], wrong=[], extras=[], verdict="correct")

GRADED = {
    "kind": "graded",
    "verdict": "partly correct",
    "reused": False,
    "missing": ["a firm label is hard to optimize"],
    "wrong": [],
    "extras": [],
    "quotes": ["It is much easier"],
    "your_verdict": None,
    "grade_choices": ["correct", "incorrect"],
    "flag": None,
    "ask_agreement": False,
    "passage": {"section": "1.3.1.2 Classification", "pages": "10–11", "text": "It is much …"},
}
"""A ``shown`` dict as the ``show`` node packs it."""

BOOK_ANSWER = {
    "question": "How is tagging different from classification?",
    "kind": "answered",
    "searches": 2,
    "answer": "Tagging can give several labels; classification gives one.",
    "citations": [
        {"section": "1.3.1.3 Tagging", "pages": "12–13", "quote": "predicts every label"},
        {"section": "1.3.1.2 Classification", "pages": "10", "quote": "picks one label"},
    ],
}
"""A ``book_answer`` dict as ``shown_answer()`` packs it."""


def next_note(shown: dict, label: str = "Review") -> dict:
    """Make the note the "next" pause hands out, with 38 new passages left and 9 reviews waiting.

    Args:
        shown: What the turn shows.
        label: The line above its question.

    Returns:
        The note.
    """
    return {"pause": "next", "label": label, "shown": shown, "counts": {"new": 38, "reviews": 9}}


def make_db(tmp_path: Path) -> Path:
    """Make a database file with one passage of 1.3.1.2 Classification and one question.

    Args:
        tmp_path: pytest's temporary folder for this test.

    Returns:
        The database file's path.
    """
    path = tmp_path / "tutor.db"
    conn = connect(path)
    topic = Topic("1.3.1.2", "Classification", 4, 49, "9")
    paragraph = Paragraph("1.3.1.2", 49, "9", "It is much easier …", 49, "9")
    save_chapter(conn, [topic], {"1.3.1.2": [[paragraph]]})
    passage_id = list_passages(conn)[0]["id"]
    question = SimpleNamespace(question="Why?", key_points=["a point"], quote="much easier")
    save_questions(conn, passage_id, [question], "v")
    conn.close()
    return path


@pytest.fixture
def fake_grading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Swap the grading tool for a fake that saves the attempt like the real one, with no LLM call.

    Args:
        monkeypatch: pytest's fixture.
    """

    def fake_grade(
        conn: sqlite3.Connection, question: sqlite3.Row, answer: str, session_id: str | None
    ) -> GradedAnswer:
        attempt_id = save_attempt(
            conn, question["id"], session_id, answer, answer, GRADE, True, "v", "m", "s"
        )
        return GradedAnswer(attempt_id, GRADE, supported=True, reused=False)

    monkeypatch.setattr(nodes, "grade_answer", fake_grade)


def test_result_markdown_shows_the_verdict_and_only_the_non_empty_lists() -> None:
    """The verdict in bold, then Missing and Based on as bullets; the empty Wrong is left out."""
    assert result_markdown(GRADED) == (
        "**Verdict: partly correct**\n"
        "\nMissing:\n- a firm label is hard to optimize\n"
        "\nBased on:\n- It is much easier"
    )


def test_result_markdown_says_when_a_grade_was_reused() -> None:
    """A repeated answer's grade says it was reused."""
    reused = {**GRADED, "reused": True}
    assert result_markdown(reused).startswith(
        "**Verdict: partly correct** (reused: you gave this answer before)"
    )


@pytest.mark.parametrize("kind", ["no_support", "nothing_to_ask"])
def test_result_markdown_shows_the_message_instead_of_a_grade(kind: str) -> None:
    """No grade to show: the message the node packed, as it is."""
    assert result_markdown({"kind": kind, "message": "A message."}) == "A message."


def test_screen_after_the_answer_pause_shows_only_the_question() -> None:
    """Pause 1: the question with an open answer box; no grade, no passage, no choice."""
    screen = screen_after("s1", {"pause": "answer", "label": "Review", "question": "Why?"})
    assert screen == Screen("s1", label="Review", question="Why?", answering=True, choosing=False)


def test_screen_after_a_grade_keeps_the_question_and_adds_the_grade_and_passage() -> None:
    """Pause 2 after Submit: question and locked answer, the grade, the passage, the choice."""
    screen = screen_after("s1", next_note(GRADED), "Why?", "my answer")
    assert (screen.label, screen.question) == ("Review", "Why?")
    # The numbers for the two buttons, fresh from the note.
    assert (screen.new_left, screen.waiting) == (38, 9)
    assert screen.answer == "my answer"
    assert screen.answering is False
    assert screen.result == result_markdown(GRADED)
    assert screen.passage_label == "The passage: 1.3.1.2 Classification, page 10–11"
    assert screen.passage == "It is much …"
    assert screen.choosing is True
    # The feedback section, with the picker's choices.
    assert screen.grade_choices == ("correct", "incorrect")
    assert screen.grade_label == "Grade is wrong? Your grade"


def test_screen_after_nothing_to_ask_shows_only_the_message_and_the_choice() -> None:
    """No passage was picked: no question, no passage; the message and the choice again."""
    shown = {"kind": "nothing_to_ask", "message": "The material doesn't cover this: 'pizza'."}
    screen = screen_after("s1", next_note(shown, label=""))
    assert screen == Screen(
        "s1", result="The material doesn't cover this: 'pizza'.", new_left=38, waiting=9
    )


@pytest.mark.usefixtures("fake_grading")
def test_a_whole_session_click_by_click(tmp_path: Path) -> None:
    """New passage → the question → Submit → the grade → Stop → the start screen."""
    graph, path = build_graph(), make_db(tmp_path)

    asking = on_study(graph, path, None, None, "new")
    assert asking.session_id is not None
    assert asking.question == "Why?"
    assert asking.answering is True

    graded = on_submit(graph, path, asking.session_id, "Why?", "it is easier")
    assert graded.session_id == asking.session_id
    assert graded.result.startswith("**Verdict: correct**")
    assert graded.passage == "It is much easier …"

    assert on_stop(graph, path, graded.session_id) == Screen(None, status=SESSION_ENDED)


def test_the_start_screen_has_both_numbers_and_no_session(tmp_path: Path) -> None:
    """Opening the page: 1 passage to study, nothing to review, and only the choice shown."""
    assert start_screen(make_db(tmp_path)) == Screen(None, new_left=1, waiting=0)


def test_review_with_nothing_waiting_keeps_the_session_open(tmp_path: Path) -> None:
    """The button is clickable at 0: it answers with a message, and offers the choice again."""
    screen = on_study(build_graph(), make_db(tmp_path), None, None, "review")
    assert screen.session_id is not None
    assert screen.result.startswith("No reviews are waiting.")
    assert (screen.question, screen.choosing, screen.new_left) == (None, True, 1)


def test_the_free_limit_ends_the_session_with_a_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Groq's free tier runs out while grading: the start screen says so, nothing crashes."""
    graph, path = build_graph(), make_db(tmp_path)

    def limited_grade(*_args: object) -> GradedAnswer:
        raise FreeLimitReached("free limit")

    monkeypatch.setattr(nodes, "grade_answer", limited_grade)
    asking = on_study(graph, path, None, None, "new")
    # The passage wasn't graded, so it's still new.
    assert on_submit(graph, path, asking.session_id, "Why?", "an answer") == Screen(
        None, status=FREE_LIMIT, new_left=1
    )


def test_a_lost_session_goes_back_to_the_start_with_a_message(tmp_path: Path) -> None:
    """A click in a tab whose session the server forgot (a restart) starts over, saying why."""
    screen = on_study(build_graph(), make_db(tmp_path), "forgotten-id", None, "new")
    assert screen == Screen(None, status=SESSION_LOST, new_left=1)


# --- Ask the book (M2) ----------------------------------------------------------------


def test_book_answer_markdown_shows_the_answer_then_each_citation() -> None:
    """Your question, the answer, then "From the book" with section, page and quote per citation."""
    assert book_answer_markdown(BOOK_ANSWER) == (
        "**You asked:** How is tagging different from classification?\n\n"
        "Tagging can give several labels; classification gives one.\n"
        "\nFrom the book:\n"
        '- 1.3.1.3 Tagging, page 12–13: *"predicts every label"*\n'
        '- 1.3.1.2 Classification, page 10: *"picks one label"*'
    )


@pytest.mark.parametrize("kind", ["no_support", "not_covered", "failed"])
def test_book_answer_markdown_shows_the_message_instead_of_an_answer(kind: str) -> None:
    """No answer to show: only your question and the message."""
    book_answer = {"question": "pizza recipes", "kind": kind, "message": "the message"}
    assert book_answer_markdown(book_answer) == "**You asked:** pizza recipes\n\nthe message"


def test_screen_after_a_question_for_the_book_keeps_the_turn_and_adds_the_answer() -> None:
    """The grade and the passage stay; the book's answer is added under them."""
    note = {**next_note(GRADED), "book_answer": BOOK_ANSWER}
    screen = screen_after("s1", note, "Why?", "my answer")
    assert screen.result == result_markdown(GRADED)
    assert screen.passage == "It is much …"
    assert screen.book_answer == book_answer_markdown(BOOK_ANSWER)
    assert screen.choosing is True


@pytest.mark.usefixtures("fake_grading")
def test_ask_resumes_the_session_and_shows_the_books_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New passage → Submit → Ask: the same turn's screen, with the book's answer added."""
    monkeypatch.setattr(nodes, "build_agent_graph", lambda: None)
    monkeypatch.setattr(nodes, "ask_the_book", lambda graph, context, question: {})
    monkeypatch.setattr(nodes, "shown_answer", lambda conn, final: BOOK_ANSWER)
    graph, path = build_graph(), make_db(tmp_path)
    asking = on_study(graph, path, None, None, "new")
    graded = on_submit(graph, path, asking.session_id, "Why?", "it is easier")

    answered = on_ask(graph, path, graded.session_id, "Why?", "it is easier", "What is tagging?")

    assert answered.session_id == graded.session_id
    assert answered.question == "Why?"
    assert answered.result == graded.result
    assert answered.book_answer == book_answer_markdown(BOOK_ANSWER)


# --- Your feedback (M3 concept "Capturing your feedback") ------------------------------


def test_result_markdown_adds_your_grade_and_the_flag_under_the_verdict() -> None:
    """The tutor's verdict stays first; your grade and the flag follow it, before the lists."""
    shown = {
        **GRADED,
        "your_verdict": "correct",
        "flag": {"reason": "Ambiguous", "note": "two readings"},
    }
    assert result_markdown(shown).startswith(
        "**Verdict: partly correct**\n"
        "\n**Your grade: correct** (it counts instead of the tutor's)\n"
        "\n*Flagged: Ambiguous: two readings. It won't be asked again.*\n"
        "\nMissing:"
    )


def test_no_support_shows_your_grade_after_the_message_and_offers_all_three() -> None:
    """Give your grade: all three choices, and your grade under the message once given."""
    shown = {
        "kind": "no_support",
        "message": "I couldn't find support for this grade.",
        "your_verdict": "incorrect",
        "grade_choices": ["correct", "partly correct"],
        "flag": None,
        "ask_agreement": False,
        "passage": GRADED["passage"],
    }
    screen = screen_after("s1", next_note(shown), "Why?", "my answer")
    assert screen.result == (
        "I couldn't find support for this grade.\n"
        "\n**Your grade: incorrect** (it counts instead of the tutor's)"
    )
    assert screen.grade_label == "Give your grade"


@pytest.mark.usefixtures("fake_grading")
def test_save_my_grade_then_flag_click_by_click(tmp_path: Path) -> None:
    """New passage → Submit → Save my grade → Flag: the same turn's screen each time, updated."""
    graph, path = build_graph(), make_db(tmp_path)
    asking = on_study(graph, path, None, None, "new")
    graded = on_submit(graph, path, asking.session_id, "Why?", "it is easier")
    # The fake grader said "correct", so the picker offers the other two.
    assert graded.grade_choices == ("partly correct", "incorrect")

    regraded = on_feedback(
        graph, path, graded.session_id, "Why?", "it is easier", {"grade": "partly correct"}
    )
    assert regraded.question == "Why?"
    assert "**Your grade: partly correct**" in regraded.result
    assert regraded.grade_choices == ("correct", "incorrect")

    flag = {"flag": {"reason": "messy_text", "note": ""}}
    flagged = on_feedback(graph, path, graded.session_id, "Why?", "it is easier", flag)
    assert "*Flagged: Messy formula or code. It won't be asked again.*" in flagged.result
    assert "**Your grade: partly correct**" in flagged.result


# --- The fixed sample and the grading report (M3 concept "Measuring the grader") -------


def test_a_sampled_grade_asks_first_and_offers_nothing_else() -> None:
    """ask_agreement → the three answers, the tutor's labelled yes; the rest waits."""
    shown = {**GRADED, "ask_agreement": True}
    screen = screen_after("s1", next_note(shown), "Why?", "my answer")
    assert screen.sample_choices == (
        ("No: it's correct", "correct"),
        ("Yes: partly correct is right", "partly correct"),
        ("No: it's incorrect", "incorrect"),
    )
    # choosing=False hides the topic box, Ask the book and the feedback section.
    assert screen.choosing is False
    # The grade and the passage stay on screen, to judge it by.
    assert screen.result == result_markdown(shown)
    assert screen.passage == "It is much …"


def test_an_ordinary_grade_has_no_samples_ask() -> None:
    """ask_agreement False → no ask, and the usual choice of what's next."""
    screen = screen_after("s1", next_note(GRADED), "Why?", "my answer")
    assert screen.sample_choices is None
    assert screen.choosing is True


def test_report_markdown_shows_the_agreement_and_both_tables() -> None:
    """From 10 sampled grades: the agreement with its count, the grade table, the flags."""
    report = Report(
        sampled=10,
        agreement=0.8,
        grade_table={
            "correct": {"correct": 4, "partly correct": 1, "incorrect": 0},
            "partly correct": {"correct": 0, "partly correct": 3, "incorrect": 0},
            "incorrect": {"correct": 0, "partly correct": 1, "incorrect": 1},
        },
        own_corrections=3,
        flags_by_reason={"Ambiguous": 2, "Incorrect": 0},
        questions_asked=40,
        questions_flagged=2,
    )
    text = report_markdown(report)
    assert "**Agreement: 80%** (8 of 10 sampled grades)" in text
    assert "| Tutor ↓ / You → | correct | partly correct | incorrect |" in text
    assert "| **correct** | 4 | 1 | 0 |" in text
    assert "Grades you corrected outside the sample: 3" in text
    assert "**Flags:** 2 of 40 asked questions (5%)" in text
    assert "| Ambiguous | 2 |" in text


def test_report_markdown_below_10_says_how_far_the_sample_is() -> None:
    """3 sampled grades: how many so far and about how many answers to go; no table."""
    report = Report(3, None, None, 0, {"Ambiguous": 0}, 0, 0)
    text = report_markdown(report)
    assert "3 of 10 sampled grades so far" in text
    assert "about 28 more graded answers" in text
    assert "Tutor ↓" not in text
    # Nothing asked yet: no share to show.
    assert "**Flags:** 0 of 0 asked questions\n" in text


def test_opening_the_report_tab_builds_it_from_the_database(tmp_path: Path) -> None:
    """on_report() reads the database file: nothing sampled yet, so 0 of 10."""
    text = on_report(make_db(tmp_path))
    assert text.startswith("## Grading report")
    assert "0 of 10 sampled grades so far" in text


# --- Multiple choice (M3 concept "Multiple-choice questions") ---------------------------


def test_a_multiple_choice_session_click_by_click(tmp_path: Path) -> None:
    """The options show unanswered, then explained with your pick; a flag keeps them there."""
    graph, path = build_graph(), make_db(tmp_path)
    conn = connect(path)
    options = [
        Option(text="No data", why_wrong="They learn from data."),
        Option(text="Easier to optimize", why_wrong=None),
        Option(text="Never wrong", why_wrong="They can be."),
        Option(text="Firm", why_wrong="They aren't."),
    ]
    question = PoolQuestion("Why probabilities?", options, 1, "much easier")
    save_mc_questions(conn, list_passages(conn)[0]["id"], [question], "v")
    conn.close()
    texts = tuple(option.text for option in options)

    asking = on_study(graph, path, None, None, "new", "mc")
    assert (asking.question, asking.options) == ("Why probabilities?", texts)
    assert (asking.answering, asking.picked) == (True, None)

    # 0 is the first option: a real pick, though Python counts 0 as false.
    graded = on_submit(graph, path, asking.session_id, asking.question, 0)
    assert (graded.options, graded.picked, graded.answering) == (texts, 0, False)
    assert graded.answer == ""
    assert graded.result == (
        "**Verdict: incorrect**\n"
        "\nOptions:\n"
        "- ❌ No data *(your pick)*: They learn from data.\n"
        "- ✅ **Easier to optimize**\n"
        "- ❌ Never wrong: They can be.\n"
        "- ❌ Firm: They aren't.\n"
        "\nBased on:\n- much easier"
    )
    # The feedback section is there for the flag, with no grades to pick from.
    assert graded.grade_choices == ()

    flag = {"flag": {"reason": "ambiguous", "note": ""}}
    flagged = on_feedback(graph, path, graded.session_id, asking.question, "", flag)
    assert "*Flagged: Ambiguous. It won't be asked again.*" in flagged.result
    assert (flagged.options, flagged.picked) == (texts, 0)


def test_the_answer_type_is_only_read_when_a_session_starts(tmp_path: Path) -> None:
    """Without one, a session is typed, as before multiple choice."""
    asking = on_study(build_graph(), make_db(tmp_path), None, None, "new")
    assert (asking.question, asking.options) == ("Why?", None)
