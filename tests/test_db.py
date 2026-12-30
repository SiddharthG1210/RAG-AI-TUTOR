"""Tests for ``tutor.db``: the topics, passages, questions, llm_calls and attempts tables.

Every test uses an in-memory database (``":memory:"``): SQLite builds it in
RAM, it starts empty, and it disappears when the connection closes, so tests
never touch ``data/tutor.db`` and never affect each other.
"""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fsrs import Card, Rating

from tutor.ask import BookAnswer, Citation
from tutor.db import (
    connect,
    count_asked_questions,
    count_flags_by_reason,
    count_own_corrections,
    find_attempt,
    find_marked_attempt,
    get_attempt,
    get_card,
    get_flag,
    get_mark,
    get_question,
    list_answer_times,
    list_due_dates,
    list_new_passages,
    list_passages,
    list_questions,
    list_reviews,
    list_skipped_passages,
    list_topics,
    list_unlogged_attempts,
    log_llm_call,
    mark_question_used,
    next_unused_question,
    sampled_grade_pairs,
    save_ask,
    save_attempt,
    save_card,
    save_chapter,
    save_flag,
    save_mark,
    save_questions,
    save_review,
    save_skip,
    skipped_passage_ids,
    supported_attempt_number,
)
from tutor.grading import Grade
from tutor.ingest.pdf import Paragraph, Topic

TOPICS = [
    Topic("1", "Introduction", 1, 41, "1"),
    Topic("1.3.1.2", "Classification", 4, 49, "9"),
]


def para(text: str, page: int, end_page: int | None = None) -> Paragraph:
    """Build a paragraph of topic 1.3.1.2, printed 40 pages below its PDF page, as in d2l.

    Args:
        text: The paragraph's text.
        page: The PDF page it starts on.
        end_page: The PDF page it ends on; the start page if not given.

    Returns:
        The paragraph.
    """
    end = end_page or page
    return Paragraph("1.3.1.2", page, str(page - 40), text, end, str(end - 40))


def test_topics_come_back_in_book_order() -> None:
    """Saved topics are read back with every column, in the order they were saved."""
    conn = connect(":memory:")
    save_chapter(conn, TOPICS, {})
    rows = list_topics(conn)
    assert [(r["number"], r["title"], r["level"], r["page"], r["page_label"]) for r in rows] == [
        ("1", "Introduction", 1, 41, "1"),
        ("1.3.1.2", "Classification", 4, 49, "9"),
    ]


def test_passages_keep_their_topic_order_text_and_page_range() -> None:
    """Each passage is saved under its topic, in order, from first to last page."""
    conn = connect(":memory:")
    passages = {
        "1.3.1.2": [
            [para("While regression models …", 49, 50), para("In classification, …", 50)],
            [para("Note that the most likely class …", 50, 51)],
        ]
    }
    save_chapter(conn, TOPICS, passages)
    rows = list_passages(conn)
    assert [(r["number"], r["position"], r["page_label"], r["end_page_label"]) for r in rows] == [
        ("1.3.1.2", 1, "9", "10"),
        ("1.3.1.2", 2, "10", "11"),
    ]
    # A passage's paragraphs are stored with a blank line between them.
    assert rows[0]["text"] == "While regression models …\n\nIn classification, …"


def test_ingesting_a_chapter_twice_fails_and_saves_nothing() -> None:
    """A repeated topic number raises, and the whole second save is rolled back."""
    conn = connect(":memory:")
    save_chapter(conn, TOPICS[:1], {})
    with pytest.raises(ValueError, match="already in the database"):
        # The new topic comes first, so it would be saved if there were no transaction.
        save_chapter(conn, [Topic("2", "Preliminaries", 1, 70, "30"), TOPICS[0]], {})
    assert [r["number"] for r in list_topics(conn)] == ["1"]


def test_questions_are_saved_in_their_passages_pool() -> None:
    """Saved questions come back for their passage, unused, with their key points as JSON."""
    conn = connect(":memory:")
    save_chapter(conn, TOPICS, {"1.3.1.2": [[para("In classification, …", 49)]]})
    passage_id = list_passages(conn)[0]["id"]
    # Any object with question, key_points and quote works; the real one is
    # tutor.questions.Question.
    question = SimpleNamespace(
        question="Why probabilities?", key_points=["easier to optimize"], quote="much easier"
    )
    save_questions(conn, passage_id, [question], "abc123def456")

    [row] = list_questions(conn, passage_id)
    assert (row["text"], row["quote"], row["prompt_version"], row["used"]) == (
        "Why probabilities?",
        "much easier",
        "abc123def456",
        0,
    )
    assert json.loads(row["key_points"]) == ["easier to optimize"]


def test_connect_adds_the_new_question_columns_to_an_old_database(tmp_path: Path) -> None:
    """A database made before multiple choice gains the columns, keeps its rows and reopens."""
    path = tmp_path / "old.db"
    # The questions table as it was before M3 concept "Multiple-choice
    # questions", with one question in it. Plain sqlite3, not connect(),
    # which would add the new columns straight away. (Foreign keys are off
    # by default here, so the question needs no real passage.)
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE questions (id INTEGER PRIMARY KEY, "
        "passage_id INTEGER NOT NULL REFERENCES passages(id), text TEXT NOT NULL, "
        "key_points TEXT NOT NULL, quote TEXT NOT NULL, prompt_version TEXT NOT NULL, "
        "used INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    old.execute(
        "INSERT INTO questions (passage_id, text, key_points, quote, prompt_version, used) "
        "VALUES (1, 'What is a label?', '[]', 'a label', 'v1', 1)"
    )
    old.commit()
    old.close()

    # Twice: the second time the columns are already there, and adding them
    # again would raise "duplicate column name".
    for _ in range(2):
        conn = connect(path)
        row = get_question(conn, 1)
        assert (row["text"], row["used"]) == ("What is a label?", 1)
        assert (row["type"], row["options"], row["correct_option"]) == ("typed", None, None)
        # Closed so Windows lets pytest delete the temporary file.
        conn.close()


def test_a_new_database_has_the_question_columns_too() -> None:
    """A database created from scratch gets the same three columns, each exactly once."""
    conn = connect(":memory:")
    names = [row["name"] for row in conn.execute("PRAGMA table_info(questions)")]
    assert names[-3:] == ["type", "options", "correct_option"]
    assert len(names) == len(set(names))


def three_passages(conn: sqlite3.Connection) -> list[int]:
    """Save three passages of topic 1.3.1.2, each with one unused question.

    Args:
        conn: An empty in-memory database.

    Returns:
        The three passages' ids, in book order.
    """
    passages = [[para("First …", 49)], [para("Second …", 50)], [para("Third …", 51)]]
    save_chapter(conn, TOPICS, {"1.3.1.2": passages})
    ids = [row["id"] for row in list_passages(conn)]
    question = SimpleNamespace(question="Why?", key_points=["a point"], quote="…")
    for passage_id in ids:
        save_questions(conn, passage_id, [question], "q-version")
    return ids


def mark_asked(conn: sqlite3.Connection, passage_id: int) -> None:
    """Mark every question of a passage as used, as the study loop does after each grade.

    Args:
        conn: An open connection.
        passage_id: The passage whose questions were asked.
    """
    for row in list_questions(conn, passage_id):
        mark_question_used(conn, row["id"])


def test_new_passages_are_the_ones_never_asked_in_book_order() -> None:
    """Passage 2 was asked, so 1 and 3 are new; written-but-unasked questions don't count."""
    conn = connect(":memory:")
    first, second, third = three_passages(conn)
    assert [row["id"] for row in list_new_passages(conn)] == [first, second, third]
    mark_asked(conn, second)
    rows = list_new_passages(conn)
    assert [row["id"] for row in rows] == [first, third]
    # Each carries its topic's number and title, like list_passages() rows.
    assert (rows[0]["number"], rows[0]["title"]) == ("1.3.1.2", "Classification")


def test_no_new_passage_left_gives_an_empty_list() -> None:
    """When every passage has been asked about, nothing is new: the button then shows 0."""
    conn = connect(":memory:")
    for passage_id in three_passages(conn):
        mark_asked(conn, passage_id)
    assert list_new_passages(conn) == []


def test_a_skipped_passage_is_never_new_again() -> None:
    """Skipping passage 1 makes passage 2 the next new one; the skip is listed with its reason."""
    conn = connect(":memory:")
    first, second, _ = three_passages(conn)
    save_skip(conn, first, "no question passed")
    assert list_new_passages(conn)[0]["id"] == second
    assert skipped_passage_ids(conn) == {first}
    row = conn.execute("SELECT reason FROM skipped_passages").fetchone()
    assert row["reason"] == "no question passed"


def test_skipping_a_passage_twice_fails_loudly() -> None:
    """A skipped passage can't be picked, so a second skip means a bug: it raises."""
    conn = connect(":memory:")
    first, _, _ = three_passages(conn)
    save_skip(conn, first, "no question passed")
    with pytest.raises(sqlite3.IntegrityError):
        save_skip(conn, first, "no question passed")


def test_skipped_passages_are_listed_in_book_order_with_section_pages_reason_and_text() -> None:
    """Skip passage 3, then passage 1: the list gives 1 then 3, each with what the script prints."""
    conn = connect(":memory:")
    first, second, third = three_passages(conn)
    # Skipped out of book order, so the list's order comes from the book, not the skips.
    save_skip(conn, third, "no question passed its quote check in 2 tries")
    save_skip(conn, first, "no question passed its quote check in 2 tries")

    rows = list_skipped_passages(conn)
    assert [row["id"] for row in rows] == [first, third]
    # The unskipped passage in the middle isn't listed.
    assert second not in {row["id"] for row in rows}
    row = rows[0]
    assert (row["number"], row["title"], row["page_label"], row["end_page_label"]) == (
        "1.3.1.2",
        "Classification",
        "9",
        "9",
    )
    assert (row["reason"], row["text"]) == (
        "no question passed its quote check in 2 tries",
        "First …",
    )
    # SQLite's CURRENT_TIMESTAMP filled in when it was skipped, e.g. '2026-12-24 10:31:07'.
    assert row["skipped_at"]


def test_no_skipped_passage_gives_an_empty_list() -> None:
    """With nothing skipped, the list is empty, so the script can say so in a plain line."""
    conn = connect(":memory:")
    three_passages(conn)
    assert list_skipped_passages(conn) == []


def test_the_next_unused_question_is_the_oldest_one_not_yet_asked() -> None:
    """Questions come out in the order they were written, skipping used ones."""
    conn = connect(":memory:")
    save_chapter(conn, TOPICS, {"1.3.1.2": [[para("In classification, …", 49)]]})
    passage_id = list_passages(conn)[0]["id"]
    questions = [
        SimpleNamespace(question=text, key_points=["a point"], quote="…")
        for text in ("First?", "Second?", "Third?")
    ]
    save_questions(conn, passage_id, questions, "q-version")

    first = next_unused_question(conn, passage_id)
    assert first["text"] == "First?"
    mark_question_used(conn, first["id"])
    assert next_unused_question(conn, passage_id)["text"] == "Second?"


def test_an_empty_or_used_up_pool_gives_none() -> None:
    """None, not an error: it's the signal to write questions."""
    conn = connect(":memory:")
    save_chapter(conn, TOPICS, {"1.3.1.2": [[para("In classification, …", 49)]]})
    passage_id = list_passages(conn)[0]["id"]
    # No questions written yet.
    assert next_unused_question(conn, passage_id) is None
    # One written and asked.
    question = SimpleNamespace(question="Why?", key_points=["a point"], quote="…")
    save_questions(conn, passage_id, [question], "q-version")
    mark_asked(conn, passage_id)
    assert next_unused_question(conn, passage_id) is None


def test_a_question_is_read_back_by_its_id() -> None:
    """get_question gives the same row the pool has; a wrong id raises."""
    conn = connect(":memory:")
    question_id = a_question_id(conn)
    assert get_question(conn, question_id)["text"] == "Why?"
    with pytest.raises(ValueError, match="No question has the id 99"):
        get_question(conn, 99)


def test_marking_a_question_that_doesnt_exist_fails_loudly() -> None:
    """A wrong id raises instead of changing nothing in silence."""
    conn = connect(":memory:")
    with pytest.raises(ValueError, match="No question has the id 99"):
        mark_question_used(conn, 99)


def test_llm_calls_are_logged() -> None:
    """Each logged call is one row with its model, purpose and tokens."""
    conn = connect(":memory:")
    log_llm_call(conn, "openai/gpt-oss-20b", "questions", 900, 600, 1500, 2.5)
    row = conn.execute("SELECT model, purpose, total_tokens, seconds FROM llm_calls").fetchone()
    assert tuple(row) == ("openai/gpt-oss-20b", "questions", 1500, 2.5)


GRADE = Grade(quotes=["much easier"], missing=[], wrong=[], extras=[], verdict="correct")


def a_question_id(conn: sqlite3.Connection) -> int:
    """Save one passage with one question, and return the question's id.

    Args:
        conn: An empty in-memory database.

    Returns:
        The question's id, for attempts to point at.
    """
    save_chapter(conn, TOPICS, {"1.3.1.2": [[para("In classification, …", 49)]]})
    passage_id = list_passages(conn)[0]["id"]
    question = SimpleNamespace(question="Why?", key_points=["a point"], quote="much easier")
    save_questions(conn, passage_id, [question], "q-version")
    return list_questions(conn, passage_id)[0]["id"]


def test_a_saved_attempt_is_found_by_the_same_answer_check() -> None:
    """Same question, tidied answer, prompt version, model and settings: found, with its grade."""
    conn = connect(":memory:")
    question_id = a_question_id(conn)
    attempt_id = save_attempt(
        conn, question_id, None, "Much Easier", "much easier", GRADE, True, "v1", "m", "s"
    )

    row = find_attempt(conn, question_id, "much easier", "v1", "m", "s")

    assert row["id"] == attempt_id
    assert (row["answer"], row["verdict"], row["supported"]) == ("Much Easier", "correct", 1)
    assert Grade.model_validate_json(row["grade_details"]) == GRADE


@pytest.mark.parametrize(
    ("tidied", "version", "model", "settings"),
    [
        ("much harder", "v1", "m", "s"),
        ("much easier", "v2", "m", "s"),
        ("much easier", "v1", "other", "s"),
        ("much easier", "v1", "m", "other"),
    ],
    ids=["another answer", "another prompt version", "another model", "other settings"],
)
def test_any_difference_means_no_match(
    tidied: str, version: str, model: str, settings: str
) -> None:
    """The match is exact on all five parts of the key, never "close enough"."""
    conn = connect(":memory:")
    question_id = a_question_id(conn)
    save_attempt(conn, question_id, None, "x", "much easier", GRADE, True, "v1", "m", "s")

    assert find_attempt(conn, question_id, tidied, version, model, settings) is None


def test_answer_times_are_each_passages_first_and_last_answer() -> None:
    """Two answers on one passage, in two sessions: one row, with the earlier and the later time."""
    conn = connect(":memory:")
    question_id = a_question_id(conn)
    assert list_answer_times(conn) == []
    times = ["2026-12-28 09:00:00", "2026-12-30 14:43:57"]
    for session_id, time in zip(["s1", "s2"], times, strict=True):
        attempt_id = save_attempt(
            conn, question_id, session_id, "a", "a", GRADE, True, "v", "m", "s"
        )
        conn.execute("UPDATE attempts SET created_at = ? WHERE id = ?", (time, attempt_id))
    [row] = list_answer_times(conn)
    assert tuple(row) == (list_passages(conn)[0]["id"], *times)


def test_an_unsupported_attempt_is_never_found() -> None:
    """An attempt whose quotes failed is saved, but the same-answer check skips it."""
    conn = connect(":memory:")
    question_id = a_question_id(conn)
    save_attempt(conn, question_id, None, "x", "much easier", GRADE, False, "v1", "m", "s")

    assert find_attempt(conn, question_id, "much easier", "v1", "m", "s") is None


def test_connect_needs_an_existing_folder(tmp_path: Path) -> None:
    """A database path in a missing folder fails with a clear error.

    ``tmp_path`` is a pytest fixture: a fresh temporary folder for this test.
    """
    with pytest.raises(FileNotFoundError, match="doesn't exist"):
        connect(tmp_path / "missing" / "tutor.db")


def test_save_ask_keeps_the_answer_as_json_and_the_ids_as_a_list() -> None:
    """An answered question: the whole BookAnswer and the shown ids come back as saved."""
    conn = connect(":memory:")
    answer = BookAnswer(citations=[Citation(passage_id=22, quote="every label")], answer="Tags.")

    ask_id = save_ask(
        conn,
        session_id="s1",
        question="What is tagging?",
        outcome="answered",
        answer=answer,
        shown_ids=[22, 21],
        searches=1,
        search_prompt_version="aaa",
        answer_prompt_version="bbb",
        model="m",
    )

    row = conn.execute("SELECT * FROM asks WHERE id = ?", (ask_id,)).fetchone()
    assert BookAnswer.model_validate_json(row["answer"]) == answer
    assert json.loads(row["shown_ids"]) == [22, 21]
    assert (row["outcome"], row["searches"], row["answer_prompt_version"]) == ("answered", 1, "bbb")


def test_save_ask_with_no_answer_call_leaves_the_answer_empty() -> None:
    """Nothing found: no answer call ran, so the answer and its prompt version are NULL."""
    conn = connect(":memory:")

    save_ask(
        conn,
        session_id="s1",
        question="pizza recipes",
        outcome="not_covered",
        answer=None,
        shown_ids=[],
        searches=2,
        search_prompt_version="aaa",
        answer_prompt_version=None,
        model="m",
    )

    row = conn.execute("SELECT answer, answer_prompt_version FROM asks").fetchone()
    assert tuple(row) == (None, None)


# --- marks and flags (M3 concept "Capturing your feedback") ----------------------------


def an_attempt(conn: sqlite3.Connection, version: str = "v1", supported: bool = True) -> int:
    """Save one question and one attempt at it ("much easier", graded correct).

    Args:
        conn: An empty in-memory database.
        version: The grader prompt's version saved with the attempt.
        supported: Whether the attempt's quotes checked out.

    Returns:
        The attempt's id.
    """
    question_id = a_question_id(conn)
    return save_attempt(
        conn, question_id, None, "x", "much easier", GRADE, supported, version, "m", "s"
    )


def test_an_attempt_is_read_back_by_its_id_and_a_missing_one_fails_loudly() -> None:
    """get_attempt() gives the row; an id that matches nothing raises."""
    conn = connect(":memory:")
    attempt_id = an_attempt(conn)
    assert get_attempt(conn, attempt_id)["verdict"] == "correct"
    with pytest.raises(ValueError, match="No attempt"):
        get_attempt(conn, attempt_id + 1)


def test_a_second_mark_replaces_the_first_and_keeps_sampled() -> None:
    """One mark per attempt: changing your mind updates the row; sampled isn't touched."""
    conn = connect(":memory:")
    attempt_id = an_attempt(conn)
    save_mark(conn, attempt_id, "incorrect")
    # As if the grading report's sample had picked this grade (M3 "Measuring the grader").
    conn.execute("UPDATE marks SET sampled = 1")

    save_mark(conn, attempt_id, None)

    assert conn.execute("SELECT COUNT(*) FROM marks").fetchone()[0] == 1
    mark = get_mark(conn, attempt_id)
    assert (mark["agrees"], mark["your_verdict"], mark["sampled"]) == (1, None, 1)


def test_your_grade_is_found_whatever_the_prompt_version_or_support() -> None:
    """A disagreeing mark is found on question + tidied answer alone, even on an unsupported one."""
    conn = connect(":memory:")
    attempt_id = an_attempt(conn, version="old-version", supported=False)
    question_id = get_attempt(conn, attempt_id)["question_id"]
    save_mark(conn, attempt_id, "partly correct")

    row = find_marked_attempt(conn, question_id, "much easier")

    assert (row["id"], row["your_verdict"]) == (attempt_id, "partly correct")
    # Still compared character by character: another answer isn't found.
    assert find_marked_attempt(conn, question_id, "much harder") is None


def test_an_agreeing_mark_is_not_your_grade() -> None:
    """Agreeing leaves the tutor's grade standing, so the marked lookup finds nothing."""
    conn = connect(":memory:")
    attempt_id = an_attempt(conn)
    question_id = get_attempt(conn, attempt_id)["question_id"]
    save_mark(conn, attempt_id, None)
    assert find_marked_attempt(conn, question_id, "much easier") is None


def test_a_flagged_question_leaves_the_pool_and_a_second_flag_replaces_the_first() -> None:
    """Flagged → next_unused_question() skips it; flagging again replaces the reason."""
    conn = connect(":memory:")
    question_id = a_question_id(conn)
    passage_id = get_question(conn, question_id)["passage_id"]
    assert next_unused_question(conn, passage_id)["id"] == question_id

    save_flag(conn, question_id, "ambiguous", None)
    save_flag(conn, question_id, "incorrect", "the passage says the opposite")

    assert next_unused_question(conn, passage_id) is None
    assert conn.execute("SELECT COUNT(*) FROM flags").fetchone()[0] == 1
    flag = get_flag(conn, question_id)
    assert (flag["reason"], flag["note"]) == ("incorrect", "the passage says the opposite")


# --- the grading report (M3 concept "Measuring the grader") ----------------------------


def graded_attempts(conn: sqlite3.Connection, grades: list[tuple[str, bool]]) -> list[int]:
    """Save one question and one attempt at it per (verdict, supported) pair, in order.

    Args:
        conn: An empty in-memory database.
        grades: Each attempt's tutor verdict and whether its quotes checked out.

    Returns:
        The attempts' ids, in the order given.
    """
    question_id = a_question_id(conn)
    ids = []
    for number, (verdict, supported) in enumerate(grades):
        # model_copy(update=...) makes a copy of the Grade with another verdict.
        grade = GRADE.model_copy(update={"verdict": verdict})
        # A different answer each time, so each attempt is its own.
        answer = f"answer {number}"
        ids.append(
            save_attempt(conn, question_id, None, answer, answer, grade, supported, "v", "m", "s")
        )
    return ids


def test_a_sampled_mark_stays_sampled_when_you_change_your_mind() -> None:
    """Your answer to the sample's ask saves sampled = 1; a later "Grade is wrong" keeps it."""
    conn = connect(":memory:")
    attempt_id = an_attempt(conn)

    save_mark(conn, attempt_id, None, sampled=True)
    save_mark(conn, attempt_id, "incorrect")

    mark = get_mark(conn, attempt_id)
    assert (mark["agrees"], mark["your_verdict"], mark["sampled"]) == (0, "incorrect", 1)


def test_supported_attempt_number_counts_only_supported_attempts() -> None:
    """1st, (an unsupported one isn't counted), 2nd; an unsupported or missing id fails loudly."""
    conn = connect(":memory:")
    first, unsupported, second = graded_attempts(
        conn, [("correct", True), ("correct", False), ("incorrect", True)]
    )

    assert supported_attempt_number(conn, first) == 1
    assert supported_attempt_number(conn, second) == 2
    with pytest.raises(ValueError, match="isn't supported"):
        supported_attempt_number(conn, unsupported)
    with pytest.raises(ValueError, match="No attempt"):
        supported_attempt_number(conn, second + 1)


def test_sampled_grade_pairs_hold_both_verdicts_and_leave_out_your_own_corrections() -> None:
    """Agreeing → (tutor's, tutor's); disagreeing → (tutor's, yours); unsampled marks left out."""
    conn = connect(":memory:")
    agreed, disagreed, corrected = graded_attempts(
        conn, [("correct", True), ("incorrect", True), ("correct", True)]
    )
    save_mark(conn, agreed, None, sampled=True)
    save_mark(conn, disagreed, "partly correct", sampled=True)
    save_mark(conn, corrected, "incorrect")

    assert sampled_grade_pairs(conn) == [
        ("correct", "correct"),
        ("incorrect", "partly correct"),
    ]


def test_the_report_counts_corrections_flags_and_asked_questions() -> None:
    """Own corrections: unsampled marks with a verdict; flags by reason; questions marked used."""
    conn = connect(":memory:")
    ids = graded_attempts(conn, [("correct", True)] * 4)
    save_mark(conn, ids[0], "incorrect")  # a correction of your own
    save_mark(conn, ids[1], None)  # a correction taken back: not a correction
    save_mark(conn, ids[2], "incorrect", sampled=True)  # in the sample: counted there
    question_id = get_attempt(conn, ids[0])["question_id"]
    save_flag(conn, question_id, "ambiguous", None)

    assert count_own_corrections(conn) == 1
    assert count_flags_by_reason(conn) == {"ambiguous": 1}
    # The question was never marked used, so nothing has been asked yet.
    assert count_asked_questions(conn) == 0
    mark_question_used(conn, question_id)
    assert count_asked_questions(conn) == 1


# --- cards and review_log (M4 concept "Scheduling with FSRS") --------------------------

NOW = datetime(2026, 12, 27, 13, 0, tzinfo=UTC)


def test_a_card_is_read_back_and_a_second_save_replaces_it() -> None:
    """A passage has one card at most, and the due column always matches the card."""
    conn = connect(":memory:")
    a_question_id(conn)
    passage_id = list_passages(conn)[0]["id"]
    assert get_card(conn, passage_id) is None  # not studied yet
    save_card(conn, passage_id, Card(card_id=passage_id, due=NOW))
    save_card(conn, passage_id, Card(card_id=passage_id, due=NOW + timedelta(days=1)))
    row = get_card(conn, passage_id)
    assert Card.from_json(row["card"]).due == NOW + timedelta(days=1)
    assert row["due"] == "2026-12-28T13:00:00+00:00"
    assert conn.execute("SELECT COUNT(*) FROM cards").fetchone()[0] == 1


def test_a_review_is_logged_with_its_rating_date_and_attempt() -> None:
    """The log keeps the rating by name, the moment in UTC, and the attempt behind it."""
    conn = connect(":memory:")
    attempt_id = an_attempt(conn)
    passage_id = list_passages(conn)[0]["id"]
    assert list_reviews(conn, passage_id) == []
    save_review(conn, passage_id, Rating.Hard, NOW, attempt_id)
    [row] = list_reviews(conn, passage_id)
    assert (row["rating"], row["reviewed_at"], row["attempt_id"]) == (
        "Hard",
        "2026-12-27T13:00:00+00:00",
        attempt_id,
    )


def test_rating_an_attempt_twice_fails_and_undoes_the_card_too() -> None:
    """In one ``with conn:`` block, a repeated attempt undoes the card saved beside it."""
    conn = connect(":memory:")
    attempt_id = an_attempt(conn)
    passage_id = list_passages(conn)[0]["id"]
    with conn:
        save_card(conn, passage_id, Card(card_id=passage_id, due=NOW))
        save_review(conn, passage_id, Rating.Good, NOW, attempt_id)
    with pytest.raises(sqlite3.IntegrityError), conn:
        save_card(conn, passage_id, Card(card_id=passage_id, due=NOW + timedelta(days=9)))
        save_review(conn, passage_id, Rating.Good, NOW, attempt_id)
    assert get_card(conn, passage_id)["due"] == "2026-12-27T13:00:00+00:00"
    assert len(list_reviews(conn, passage_id)) == 1


def test_due_dates_come_oldest_first_then_in_book_order_without_skipped_passages() -> None:
    """Passages 1 and 3 share a day, so book order decides; the skipped 2 is left out."""
    conn = connect(":memory:")
    first, second, third = three_passages(conn)
    for passage_id, days in ((third, 1), (first, 1), (second, 0)):
        save_card(conn, passage_id, Card(card_id=passage_id, due=NOW + timedelta(days=days)))
    assert [row["passage_id"] for row in list_due_dates(conn)] == [second, first, third]
    save_skip(conn, second, "no question passed")
    assert [tuple(row) for row in list_due_dates(conn)] == [
        (first, "2026-12-28T13:00:00+00:00"),
        (third, "2026-12-28T13:00:00+00:00"),
    ]


def test_unlogged_attempts_are_the_ones_without_a_review_oldest_first() -> None:
    """A logged answer drops out of the list; the rest keep the order they were given in."""
    conn = connect(":memory:")
    first = an_attempt(conn)
    question_id = get_attempt(conn, first)["question_id"]
    second, third = (
        save_attempt(conn, question_id, None, text, text, GRADE, True, "v1", "m", "s")
        for text in ("second answer", "third answer")
    )
    passage_id = list_passages(conn)[0]["id"]
    with conn:
        save_review(conn, passage_id, Rating.Good, NOW, second)
    assert [row["id"] for row in list_unlogged_attempts(conn)] == [first, third]
