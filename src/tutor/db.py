"""The tutor's SQLite database: the connection, the tables, and plain-SQL reads and writes.

SQLite keeps the whole database in one file (``data/tutor.db``), and Python's
built-in ``sqlite3`` module talks to it, so there's no server and nothing to
install. The SQL is written by hand, with no ORM, so every query is visible
(PLAN.md › Tech). SQLite is the tutor's source of truth, embeddings included.

Tables arrive milestone by milestone (PLAN.md › Data). This module has:

- **topics** (M1 concept "Turning the PDF into prose with page numbers"):
  one row per section the tutor quizzes on.
- **passages** (M1 concept "Chunking"): the 120–350-word pieces of each
  topic that questions are written from, with their page ranges.
- **embeddings** (M1 concept "Embeddings and vector search"): each
  passage's vector, written and read by ``tutor.retrieval.store``.
- **questions** (M1 concept "Structured output (question writing)"): each
  passage's pool of checked questions, asked one per review. From M3
  concept "Multiple-choice questions", three more columns say whether a
  question is typed or multiple choice, and hold its options
  (``QUESTION_COLUMNS_ADDED``).
- **llm_calls** (same concept): one row per LLM call, with its tokens, to
  keep an eye on the free tier.
- **attempts** (M1 concept "Grading grounded in the passage"): one row per
  graded answer, with the grade and what it was based on. The same-answer
  check looks here before calling the LLM.
- **skipped_passages** (M1 concept "Conditional edges"): passages whose
  questions failed twice, so the tutor never picks them again.
- **asks** (M2 concept "Answers grounded in several passages"): one row per
  Ask the book question, with the answer, what it cited, and how it ended.
- **marks** (M3 concept "Capturing your feedback"): your verdict on a grade,
  one row per attempt. "Grade is wrong" writes it; the same-answer check
  reads it first, so your grade wins. From M3 concept "Measuring the
  grader", your answer to "Is this grade right?" on every 4th grade is saved
  here too, with ``sampled = 1``, and the grading report reads those rows.
- **flags** (same concept): a question you flagged, with one of 4 reasons,
  one row per question. A flagged question leaves the pool.
- **cards** (M4 concept "Scheduling with FSRS"): each studied passage's FSRS
  card, one row per passage, replaced after every review. Its due date says
  when the passage should come back.
- **review_log** (same concept): one row per rating given to FSRS, never
  changed afterwards. A card only shows where things stand now; the log
  shows how it got there.
"""

import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

from tutor.ingest.pdf import Paragraph, Topic

# TYPE_CHECKING is False when the program runs, so this import only happens
# for type checkers and editors. tutor.questions imports this module, so
# importing it back at run time would be a circular import.
if TYPE_CHECKING:
    from datetime import datetime

    from fsrs import Card, Rating

    from tutor.ask import BookAnswer
    from tutor.grading import Grade
    from tutor.mc import PoolQuestion
    from tutor.questions import Question

# "CREATE TABLE IF NOT EXISTS" makes the schema safe to run on every
# connection: it creates missing tables and leaves existing ones alone.
SCHEMA = """
CREATE TABLE IF NOT EXISTS topics (
    id         INTEGER PRIMARY KEY,   -- SQLite numbers rows itself; book order
    number     TEXT    NOT NULL UNIQUE,  -- section number, e.g. '1.3.1.2'
    title      TEXT    NOT NULL,      -- e.g. 'Classification'
    level      INTEGER NOT NULL,      -- 1 = chapter, 2 = section, and so on
    page       INTEGER NOT NULL,      -- PDF page of the heading, counted from 1
    page_label TEXT    NOT NULL       -- the page number printed in the book
);

CREATE TABLE IF NOT EXISTS passages (
    id             INTEGER PRIMARY KEY,
    -- Which topic it belongs to. REFERENCES makes it a foreign key: SQLite
    -- refuses a passage whose topic_id isn't a real row in topics.
    topic_id       INTEGER NOT NULL REFERENCES topics(id),
    position       INTEGER NOT NULL,  -- 1, 2, 3 … in book order within its topic
    text           TEXT    NOT NULL,  -- its paragraphs, separated by blank lines
    page           INTEGER NOT NULL,  -- PDF page it starts on
    page_label     TEXT    NOT NULL,  -- printed page it starts on
    end_page       INTEGER NOT NULL,  -- PDF page it ends on
    end_page_label TEXT    NOT NULL,  -- printed page it ends on
    UNIQUE (topic_id, position)
);

CREATE TABLE IF NOT EXISTS embeddings (
    -- One vector per passage: the passage's id is also this table's key.
    passage_id INTEGER PRIMARY KEY REFERENCES passages(id),
    model      TEXT    NOT NULL,  -- the model that made it, e.g. 'BAAI/bge-small-en-v1.5'
    -- The vector's 384 numbers as raw bytes (4 bytes each, so 1,536 bytes).
    -- A BLOB ("binary large object") stores bytes exactly as given.
    vector     BLOB    NOT NULL
);

CREATE TABLE IF NOT EXISTS questions (
    id             INTEGER PRIMARY KEY,
    passage_id     INTEGER NOT NULL REFERENCES passages(id),
    text           TEXT    NOT NULL,  -- the question itself
    key_points     TEXT    NOT NULL,  -- what a good answer contains: a JSON list of strings
    quote          TEXT    NOT NULL,  -- the passage's words it's based on, as the LLM copied them
    -- The first 12 characters of the prompt file's SHA-256 hash, so a change
    -- in the questions can be traced to the prompt change behind it.
    prompt_version TEXT    NOT NULL,
    used           INTEGER NOT NULL DEFAULT 0,  -- 0 = still in the pool, 1 = already asked
    created_at     TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
    -- Three more columns (type, options, correct_option) are added right
    -- after this script runs: see QUESTION_COLUMNS_ADDED below.
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id                INTEGER PRIMARY KEY,
    model             TEXT    NOT NULL,  -- e.g. 'openai/gpt-oss-20b'
    purpose           TEXT    NOT NULL,  -- what the call was for, e.g. 'questions'
    prompt_tokens     INTEGER NOT NULL,  -- tokens sent: instructions plus passage
    completion_tokens INTEGER NOT NULL,  -- tokens written back, reasoning included
    total_tokens      INTEGER NOT NULL,  -- what counts against the free-tier limits
    seconds           REAL    NOT NULL,  -- how long the call took
    called_at         TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS attempts (
    id             INTEGER PRIMARY KEY,
    question_id    INTEGER NOT NULL REFERENCES questions(id),
    -- The study session it belongs to (LangGraph's thread id, from the M1
    -- concept "Pausing for your answer"). Empty (NULL) until sessions exist.
    -- It's here from the start because "CREATE TABLE IF NOT EXISTS" never
    -- adds a column to a table that already exists.
    session_id     TEXT,
    answer         TEXT    NOT NULL,  -- your answer, exactly as typed
    tidied_answer  TEXT    NOT NULL,  -- lowercase, spaces tidied: what the same-answer check uses
    verdict        TEXT    NOT NULL,  -- 'correct', 'partly correct' or 'incorrect'
    -- The LLM's whole Grade as JSON: quotes, missing, wrong, extras and grade.
    grade_details  TEXT    NOT NULL,
    -- 1 = every quote is really in the passage; 0 = the tutor showed
    -- "I couldn't find support for this grade", and the attempt is never reused.
    supported      INTEGER NOT NULL,
    prompt_version TEXT    NOT NULL,  -- the grader prompt's version (a hash of prompts/grader.md)
    model          TEXT    NOT NULL,  -- the grading model, e.g. 'openai/gpt-oss-120b'
    settings       TEXT    NOT NULL,  -- the call's settings, e.g. 'reasoning_effort=medium'
    created_at     TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS skipped_passages (
    -- A passage whose questions failed twice in a row, so it's never picked
    -- again. A table of its own, not a column on passages, because "CREATE
    -- TABLE IF NOT EXISTS" never adds a column to a table that already exists.
    passage_id INTEGER PRIMARY KEY REFERENCES passages(id),
    reason     TEXT    NOT NULL,  -- why, e.g. 'no question passed its quote check in 2 tries'
    skipped_at TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS asks (
    id                    INTEGER PRIMARY KEY,
    session_id            TEXT    NOT NULL,  -- the study session (or a scripts/ask.py run)
    question              TEXT    NOT NULL,  -- your question, exactly as typed
    -- How it ended: 'answered' (every citation checked out), 'no_support'
    -- (one didn't, so "I couldn't find support for this answer" was shown) or
    -- 'not_covered' (no search found a passage close enough).
    outcome               TEXT    NOT NULL,
    -- The LLM's whole BookAnswer as JSON: the answer and each citation (the
    -- passage id and its quote). NULL for 'not_covered': no answer call ran.
    answer                TEXT,
    shown_ids             TEXT    NOT NULL,  -- the passage ids the searches handed out: a JSON list
    searches              INTEGER NOT NULL,  -- how many searches ran, 0 to 3
    search_prompt_version TEXT    NOT NULL,  -- a hash of prompts/ask_book.md
    answer_prompt_version TEXT,              -- a hash of prompts/ask_answer.md; NULL with no answer
    model                 TEXT    NOT NULL,  -- e.g. 'openai/gpt-oss-20b'
    asked_at              TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS marks (
    id           INTEGER PRIMARY KEY,
    -- UNIQUE: one mark per attempt. Changing your mind replaces the row
    -- (save_mark() uses an "upsert"), so the latest choice is the one kept.
    attempt_id   INTEGER NOT NULL UNIQUE REFERENCES attempts(id),
    -- 1 = you agree with the tutor's verdict; 0 = you don't, and your_verdict
    -- holds yours. "Grade is wrong" writes 0; picking the tutor's own verdict
    -- again (taking a correction back) writes 1.
    agrees       INTEGER NOT NULL,
    -- Your verdict: 'correct', 'partly correct' or 'incorrect'. NULL when you
    -- agree: the tutor's verdict stands, so there's nothing of yours to store.
    your_verdict TEXT,
    -- 1 = the tutor asked you to agree or disagree, as part of the grading
    -- report's fixed sample (M3 concept "Measuring the grader"); 0 = you
    -- chose to correct this grade yourself. It's here from the start because
    -- "CREATE TABLE IF NOT EXISTS" never adds a column to a table that exists.
    sampled      INTEGER NOT NULL DEFAULT 0,
    marked_at    TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS flags (
    id          INTEGER PRIMARY KEY,
    -- UNIQUE: one flag per question; flagging it again replaces the reason.
    question_id INTEGER NOT NULL UNIQUE REFERENCES questions(id),
    -- One of tutor.feedback.FLAG_REASONS' keys: 'not_answerable', 'ambiguous',
    -- 'incorrect' or 'messy_text'. feedback.py checks it before saving.
    reason      TEXT    NOT NULL,
    note        TEXT,              -- what you typed, or NULL for no note
    flagged_at  TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cards (
    -- One card per studied passage: the passage's id is also this table's key.
    passage_id INTEGER PRIMARY KEY REFERENCES passages(id),
    -- The whole FSRS card as JSON (Card.to_json()): how strong your memory
    -- of the passage is, its difficulty, its due date and its last review.
    card       TEXT    NOT NULL,
    -- The card's due date again, in a column of its own so SQL can sort and
    -- filter on it, in UTC, e.g. '2026-12-28T13:19:21+00:00'. Every date here
    -- has this same form, so comparing the texts compares the dates.
    due        TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS review_log (
    id          INTEGER PRIMARY KEY,
    passage_id  INTEGER NOT NULL REFERENCES passages(id),
    rating      TEXT    NOT NULL,  -- what FSRS was told: 'Again', 'Hard' or 'Good'
    -- The study day FSRS was given, in the same form as cards.due (12:00 UTC on
    -- its date). The exact time you answered is the attempt's created_at.
    reviewed_at TEXT    NOT NULL,
    -- The attempt the rating came from. UNIQUE: an attempt is rated at most
    -- once, so counting one answer twice by mistake fails instead of quietly
    -- moving the due date.
    attempt_id  INTEGER NOT NULL UNIQUE REFERENCES attempts(id)
);
"""

QUESTION_COLUMNS_ADDED = {
    # 'typed' or 'mc' (multiple choice). SQLite only accepts a NOT NULL column
    # on a table that already has rows if it has a default to fill them with.
    # 'typed' is also the true value for every question written before
    # multiple choice existed.
    "type": "TEXT NOT NULL DEFAULT 'typed'",
    # Multiple choice only: the 4 options as one JSON string, with why each
    # wrong one is wrong. NULL for a typed question.
    "options": "TEXT",
    # Multiple choice only: the right option's position in that list, counted
    # from 0. NULL for a typed question.
    "correct_option": "INTEGER",
}
"""Columns the questions table gained after it first shipped: name → SQL definition.

M3 concept "Multiple-choice questions". They're not in ``SCHEMA``, because
"CREATE TABLE IF NOT EXISTS" skips a table that exists, so a database made
before M3 would never get them. ``add_missing_question_columns()`` adds them
to old and new databases alike, so each column is defined in one place only."""


def add_missing_question_columns(conn: sqlite3.Connection) -> None:
    """Give the questions table any column from ``QUESTION_COLUMNS_ADDED`` it doesn't have yet.

    A change to an existing database's tables is called a migration. Bigger
    projects use a tool that numbers and records each one (Alembic, for
    example); with three added columns, checking what's there is enough.
    ``connect()`` calls this every time, so it must be safe to repeat: once
    the columns exist, it changes nothing.

    Args:
        conn: An open connection whose questions table exists.
    """
    # "PRAGMA table_info(<table>)" is SQLite's way to describe a table: one
    # row per column, with the column's name under "name".
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(questions)")}
    for name, definition in QUESTION_COLUMNS_ADDED.items():
        if name not in existing:
            # "ALTER TABLE ... ADD COLUMN" keeps every row and fills the new
            # column with its default (NULL if it has none). SQL can't take a
            # column name as a "?" value, so it's pasted into the text; that's
            # safe here because both parts are constants from this file.
            conn.execute(f"ALTER TABLE questions ADD COLUMN {name} {definition}")


def connect(path: Path | str) -> sqlite3.Connection:
    """Open the database, creating the file, its tables and any newer columns if needed.

    Args:
        path: The database file, or ``":memory:"`` for a temporary in-memory
            database (what the tests use).

    Returns:
        An open connection. Rows come back as ``sqlite3.Row``, so columns can
        be read by name (``row["title"]``) as well as by position.

    Raises:
        FileNotFoundError: If the folder the file should go in doesn't exist.
    """
    if str(path) != ":memory:" and not Path(path).parent.is_dir():
        raise FileNotFoundError(f"The folder for the database doesn't exist: {Path(path).parent}")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    # SQLite ignores foreign keys (the REFERENCES in passages) unless this is
    # switched on for each connection.
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    add_missing_question_columns(conn)
    return conn


def save_chapter(
    conn: sqlite3.Connection,
    topics: list[Topic],
    passages: dict[str, list[list[Paragraph]]],
) -> None:
    """Save a chapter's topics and passages, all or nothing.

    ``with conn:`` wraps every insert in one transaction: it commits if they
    all succeed and rolls back if any fails, so a failed ingest never leaves
    half a chapter behind.

    Args:
        conn: An open connection.
        topics: The chapter's topics, in book order.
        passages: Each topic's passages, keyed by topic number, as
            ``chunk_chapter()`` returns them. Each passage is a list of
            paragraphs.

    Raises:
        ValueError: If a topic with the same number is already saved, which
            means the chapter was ingested before.
    """
    try:
        with conn:
            for topic in topics:
                # The "?" placeholders let sqlite3 insert the values safely,
                # instead of pasting them into the SQL text.
                cursor = conn.execute(
                    "INSERT INTO topics (number, title, level, page, page_label) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (topic.number, topic.title, topic.level, topic.page, topic.page_label),
                )
                # lastrowid is the id SQLite just gave this topic's row; the
                # passages point at it.
                topic_id = cursor.lastrowid
                rows = [
                    (
                        topic_id,
                        position,
                        "\n\n".join(paragraph.text for paragraph in passage),
                        # A passage runs from its first paragraph's start page
                        # to its last paragraph's end page.
                        passage[0].page,
                        passage[0].page_label,
                        passage[-1].end_page,
                        passage[-1].end_page_label,
                    )
                    for position, passage in enumerate(passages.get(topic.number, []), start=1)
                ]
                conn.executemany(
                    "INSERT INTO passages (topic_id, position, text, page, page_label, "
                    "end_page, end_page_label) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
    except sqlite3.IntegrityError as error:
        # UNIQUE on topics.number: the same section can't be saved twice.
        raise ValueError(
            "This chapter's topics are already in the database. Studied passages are "
            "never re-cut (PLAN.md › Data), so to ingest it again before studying it, "
            "delete data/tutor.db first."
        ) from error


def list_topics(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return every saved topic, in book order.

    Args:
        conn: An open connection.

    Returns:
        One row per topic, with the columns of the topics table.
    """
    return conn.execute(
        "SELECT id, number, title, level, page, page_label FROM topics ORDER BY id"
    ).fetchall()


def get_passage(conn: sqlite3.Connection, passage_id: int) -> sqlite3.Row:
    """Return one passage with its topic's number and title.

    Args:
        conn: An open connection.
        passage_id: The passage's id, e.g. one that ``search()`` picked.

    Returns:
        The passage's row: the same columns as ``list_passages()`` gives.

    Raises:
        ValueError: If no passage has that id.
    """
    row = conn.execute(
        "SELECT passages.*, topics.number, topics.title "
        "FROM passages JOIN topics ON topics.id = passages.topic_id "
        "WHERE passages.id = ?",
        (passage_id,),
    ).fetchone()
    # fetchone() gives None when no row matched.
    if row is None:
        raise ValueError(f"No passage has the id {passage_id}.")
    return row


def list_passages(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return every saved passage with its topic's number and title, in book order.

    Args:
        conn: An open connection.

    Returns:
        One row per passage: its own columns plus ``number`` and ``title``
        from its topic. The JOIN matches each passage to its topic row.
    """
    return conn.execute(
        "SELECT passages.*, topics.number, topics.title "
        "FROM passages JOIN topics ON topics.id = passages.topic_id "
        "ORDER BY topics.id, passages.position"
    ).fetchall()


def list_new_passages(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return every passage you've never been asked about, in book order.

    The New passage button uses this one list twice: its length is the
    number on the button, and its first row is the passage you get
    (``tutor.picking``). A passage is new while none of its questions has
    ``used = 1``. A question is marked used only after its answer is graded,
    so a question you stopped before answering leaves its passage new, and it
    comes back next session. A passage whose questions were written but never
    asked is still new. A skipped passage (``save_skip()``) is never new again.

    Args:
        conn: An open connection.

    Returns:
        The passages' rows, with the same columns as ``list_passages()``
        gives; an empty list once every passage has been studied or skipped.
    """
    # The same SELECT, JOIN and ORDER BY as list_passages(), plus two filters.
    # "NOT EXISTS (subquery)" keeps a passage only if the subquery finds no
    # row. The first: no question of this passage with used = 1. The second:
    # the passage isn't in skipped_passages. Each subquery runs once per
    # passage, reading that passage's id as passages.id.
    return conn.execute(
        "SELECT passages.*, topics.number, topics.title "
        "FROM passages JOIN topics ON topics.id = passages.topic_id "
        "WHERE NOT EXISTS ("
        "    SELECT 1 FROM questions "
        "    WHERE questions.passage_id = passages.id AND questions.used = 1"
        ") "
        "AND NOT EXISTS ("
        "    SELECT 1 FROM skipped_passages WHERE skipped_passages.passage_id = passages.id"
        ") "
        "ORDER BY topics.id, passages.position"
    ).fetchall()


def save_skip(conn: sqlite3.Connection, passage_id: int, reason: str) -> None:
    """Skip a passage for good: neither a button nor a typed topic picks it again.

    The study loop's ``skip_passage`` step calls this when no question about
    the passage passed its quote check in 2 tries (PLAN.md › Quotes checked in
    code). The passages stay listed, so a later check can show what went wrong
    with them (often code or math the PDF step turned into messy text).

    Args:
        conn: An open connection.
        passage_id: The passage to skip.
        reason: Why, e.g. "no question passed its quote check in 2 tries".

    Raises:
        sqlite3.IntegrityError: If the passage is already skipped (a skipped
            passage can't be picked, so skipping it twice is a bug), or no
            passage has that id.
    """
    with conn:
        conn.execute(
            "INSERT INTO skipped_passages (passage_id, reason) VALUES (?, ?)", (passage_id, reason)
        )


def list_answer_times(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return when each passage you've answered a question about was first and last answered.

    ``tutor.picking`` turns the two times into study days. The last one says
    whether the passage was already asked today, so it isn't picked again.
    The first one says whether today was its first study or a review. The
    sessions don't matter, only the days (PLAN.md › What the two buttons pick).

    Args:
        conn: An open connection.

    Returns:
        One row per answered passage: ``passage_id``, ``first_at`` and
        ``last_at``, both as SQLite's CURRENT_TIMESTAMP writes them (UTC).
    """
    # An attempt points at its question, and the question at its passage, so
    # the JOIN reads each attempt's passage. GROUP BY puts each passage's
    # attempts together, and MIN() and MAX() pick the earliest and the latest.
    # The times are text like '2026-12-30 14:43:57', which sorts by date.
    return conn.execute(
        "SELECT questions.passage_id, "
        "MIN(attempts.created_at) AS first_at, MAX(attempts.created_at) AS last_at "
        "FROM attempts JOIN questions ON questions.id = attempts.question_id "
        "GROUP BY questions.passage_id"
    ).fetchall()


def count_session_attempts(conn: sqlite3.Connection, session_id: str) -> int:
    """Count the questions you've answered so far in one study session.

    A mixed session (M3 concept "Multiple-choice questions") uses it to tell
    when the next multiple-choice question is due.

    Args:
        conn: An open connection.
        session_id: The session's id, saved with each attempt.

    Returns:
        How many attempts carry that id; 0 at the start of a session.
    """
    return conn.execute(
        "SELECT COUNT(*) FROM attempts WHERE session_id = ?", (session_id,)
    ).fetchone()[0]


def skipped_passage_ids(conn: sqlite3.Connection) -> set[int]:
    """Return the ids of every skipped passage.

    ``pick_passage`` uses this to pass over skipped passages among a typed
    topic's search results.

    Args:
        conn: An open connection.

    Returns:
        The skipped passages' ids; an empty set if none is skipped.
    """
    return {row["passage_id"] for row in conn.execute("SELECT passage_id FROM skipped_passages")}


def list_skipped_passages(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return every skipped passage with its section, pages, reason and text, in book order.

    ``scripts/list_skipped.py`` prints these, so you can see what went wrong
    with each skipped passage (PLAN.md › Quotes checked in code: the skipped
    passages can be listed). The cause usually shows in the text itself: code
    or math that the PDF step turned into messy text, which the LLM can't
    quote back exactly.

    Args:
        conn: An open connection.

    Returns:
        One row per skipped passage: the same columns as ``list_passages()``
        gives (the passage's own columns, plus ``number`` and ``title`` from
        its topic), plus ``reason`` and ``skipped_at`` from the skip. An empty
        list if no passage is skipped.
    """
    # Two JOINs chain the three tables: each skip points at its passage, and
    # each passage at its topic. Starting FROM skipped_passages keeps only the
    # passages that were skipped (a plain JOIN drops rows with no match).
    # The ORDER BY is list_passages()' book order, not the order of the skips.
    return conn.execute(
        "SELECT passages.*, topics.number, topics.title, "
        "skipped_passages.reason, skipped_passages.skipped_at "
        "FROM skipped_passages "
        "JOIN passages ON passages.id = skipped_passages.passage_id "
        "JOIN topics ON topics.id = passages.topic_id "
        "ORDER BY topics.id, passages.position"
    ).fetchall()


def save_questions(
    conn: sqlite3.Connection, passage_id: int, questions: list["Question"], prompt_version: str
) -> None:
    """Add checked questions to a passage's pool, all or nothing.

    Args:
        conn: An open connection.
        passage_id: The passage they were written from.
        questions: The questions whose quotes passed the check.
        prompt_version: The question-writing prompt's version (from ``load_prompt()``).
    """
    rows = [
        # json.dumps turns the list of key points into one string, e.g.
        # '["firm categories are hard to optimize", "..."]', since a column
        # holds one value. json.loads turns it back into a list.
        (passage_id, q.question, json.dumps(q.key_points), q.quote, prompt_version)
        for q in questions
    ]
    with conn:
        conn.executemany(
            "INSERT INTO questions (passage_id, text, key_points, quote, prompt_version) "
            "VALUES (?, ?, ?, ?, ?)",
            rows,
        )


def save_mc_questions(
    conn: sqlite3.Connection,
    passage_id: int,
    questions: list["PoolQuestion"],
    prompt_version: str,
) -> None:
    """Add checked multiple-choice questions to a passage's MC pool, all or nothing.

    M3 concept "Multiple-choice questions". They share the questions table
    with the typed ones, so attempts and flags can point at either kind.

    Args:
        conn: An open connection.
        passage_id: The passage they were written from.
        questions: The questions that passed the checks, options shuffled.
        prompt_version: The MC-writing prompt's version (from ``load_prompt()``).
    """
    rows = [
        (
            passage_id,
            q.question,
            # Key points are for the LLM that grades typed answers. An MC
            # question has none, and the column can't be NULL: an empty list.
            "[]",
            q.quote,
            prompt_version,
            # model_dump() turns each Option into a plain dict, which
            # json.dumps can write.
            json.dumps([option.model_dump() for option in q.options]),
            q.correct_option,
        )
        for q in questions
    ]
    with conn:
        conn.executemany(
            "INSERT INTO questions (passage_id, text, key_points, quote, prompt_version, "
            "type, options, correct_option) VALUES (?, ?, ?, ?, ?, 'mc', ?, ?)",
            rows,
        )


def list_questions(conn: sqlite3.Connection, passage_id: int) -> list[sqlite3.Row]:
    """Return every question ever written for a passage, oldest first, used or not.

    A refill sends these to the question writer, so it doesn't repeat them.

    Args:
        conn: An open connection.
        passage_id: The passage.

    Returns:
        One row per question. ``key_points`` is a JSON string; ``json.loads``
        turns it back into a list.
    """
    return conn.execute(
        "SELECT * FROM questions WHERE passage_id = ? ORDER BY id", (passage_id,)
    ).fetchall()


def get_question(conn: sqlite3.Connection, question_id: int) -> sqlite3.Row:
    """Return one question by its id.

    The study loop's state keeps only the question's id (a row can't be
    saved when the graph pauses, from the M1 concept "Pausing for your
    answer"), so each step that needs the question reads it here.

    Args:
        conn: An open connection.
        question_id: The question's id.

    Returns:
        The question's row, with ``id``, ``passage_id``, ``text``,
        ``key_points`` (a JSON string) and ``quote``.

    Raises:
        ValueError: If no question has that id.
    """
    row = conn.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone()
    # fetchone() gives None when no row matched.
    if row is None:
        raise ValueError(f"No question has the id {question_id}.")
    return row


def next_unused_question(
    conn: sqlite3.Connection, passage_id: int, question_type: str = "typed"
) -> sqlite3.Row | None:
    """Return the passage's oldest question of one type that hasn't been asked or flagged, or None.

    The study loop's ``get_question`` step calls this on every turn, once
    the passage is picked. ``None`` isn't an error: an empty pool is the
    normal signal to write questions (PLAN.md › Decisions › Reviews), the
    same way ``find_attempt()`` gives ``None`` for "no earlier answer".

    A flagged question (M3 concept "Capturing your feedback") is left out
    even if ``used`` were ever reset, so it's never asked again (M3's "Done
    when": a flagged question is never asked again).

    Args:
        conn: An open connection.
        passage_id: The passage picked for this turn.
        question_type: ``"typed"``, or ``"mc"`` for multiple choice (M3
            concept "Multiple-choice questions"). Each type is a pool of its
            own, so one running out never hands you the other.

    Returns:
        The question's row, with ``id``, ``passage_id``, ``text``,
        ``key_points`` (a JSON string) and ``quote``: what
        ``grade_answer()`` needs. ``None`` if every question of that type
        is used, or the passage has none yet.
    """
    # Lowest id first: the order the questions were written in. LIMIT 1
    # keeps only that one. "NOT EXISTS (subquery)" drops a question that has
    # a row in flags, the same way list_new_passages() drops skipped passages.
    return conn.execute(
        "SELECT * FROM questions WHERE passage_id = ? AND type = ? AND used = 0 "
        "AND NOT EXISTS (SELECT 1 FROM flags WHERE flags.question_id = questions.id) "
        "ORDER BY id LIMIT 1",
        (passage_id, question_type),
    ).fetchone()


def mark_question_used(conn: sqlite3.Connection, question_id: int) -> None:
    """Mark a question as asked, so it never comes back and its passage is no longer new.

    The study loop's ``grade`` step calls this right after the answer is
    graded, never earlier: a question you stopped before answering stays
    unused, so it comes back next session.

    Args:
        conn: An open connection.
        question_id: The question that was just graded.

    Raises:
        ValueError: If no question has that id.
    """
    # "with conn" commits the change, or rolls it back if anything fails.
    with conn:
        cursor = conn.execute("UPDATE questions SET used = 1 WHERE id = ?", (question_id,))
    # rowcount is how many rows the UPDATE changed: 0 means the id matched
    # nothing, which would otherwise pass silently.
    if cursor.rowcount == 0:
        raise ValueError(f"No question has the id {question_id}.")


def log_llm_call(
    conn: sqlite3.Connection,
    model: str,
    purpose: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    seconds: float,
) -> None:
    """Record one LLM call and the tokens it used (PLAN.md › Free-tier guard).

    Args:
        conn: An open connection.
        model: The model that answered.
        purpose: What the call was for, e.g. "questions".
        prompt_tokens: Tokens sent.
        completion_tokens: Tokens written back, reasoning included.
        total_tokens: The two together: what counts against the free-tier limits.
        seconds: How long the call took.
    """
    with conn:
        conn.execute(
            "INSERT INTO llm_calls (model, purpose, prompt_tokens, completion_tokens, "
            "total_tokens, seconds) VALUES (?, ?, ?, ?, ?, ?)",
            (model, purpose, prompt_tokens, completion_tokens, total_tokens, seconds),
        )


def save_attempt(
    conn: sqlite3.Connection,
    question_id: int,
    session_id: str | None,
    answer: str,
    tidied_answer: str,
    grade: "Grade",
    supported: bool,
    prompt_version: str,
    model: str,
    settings: str,
) -> int:
    """Save one graded answer.

    Args:
        conn: An open connection.
        question_id: The question that was answered.
        session_id: The study session, or None before sessions exist.
        answer: The answer exactly as typed.
        tidied_answer: The answer lowercased with its spaces tidied.
        grade: The LLM's Grade, saved whole as JSON.
        supported: Whether every quote in the grade is really in the passage.
        prompt_version: The grader prompt's version (from ``load_prompt()``).
        model: The grading model.
        settings: The call's settings, e.g. "reasoning_effort=medium".

    Returns:
        The new attempt's id.
    """
    with conn:
        cursor = conn.execute(
            "INSERT INTO attempts (question_id, session_id, answer, tidied_answer, verdict, "
            "grade_details, supported, prompt_version, model, settings) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                question_id,
                session_id,
                answer,
                tidied_answer,
                grade.verdict,
                # model_dump_json() turns the whole Grade into one JSON string;
                # Grade.model_validate_json() turns it back into a Grade.
                grade.model_dump_json(),
                # SQLite has no true/false type: int(True) is 1, int(False) is 0.
                int(supported),
                prompt_version,
                model,
                settings,
            ),
        )
    return cursor.lastrowid


def find_attempt(
    conn: sqlite3.Connection,
    question_id: int,
    tidied_answer: str,
    prompt_version: str,
    model: str,
    settings: str,
) -> sqlite3.Row | None:
    """Find an earlier supported attempt with exactly this answer to this question.

    This is the same-answer check (PLAN.md › How the tutor behaves › Same
    answer, same grade). The SQL "=" compares the tidied answers character
    by character, so one changed word means no match. The prompt version,
    model and settings must match too, so changing any of them grades
    answers afresh. Attempts whose quotes failed are skipped, so the same
    answer sent again gets a fresh try instead of "no support" forever.

    Args:
        conn: An open connection.
        question_id: The question being answered.
        tidied_answer: The answer, tidied by ``tidy_answer()``.
        prompt_version: The grader prompt's current version.
        model: The grading model about to be used.
        settings: The call's settings about to be used.

    Returns:
        The most recent matching attempt, or None if there is none. None
        isn't an error here: it just means the answer has to be graded.
    """
    return conn.execute(
        "SELECT * FROM attempts WHERE question_id = ? AND tidied_answer = ? "
        "AND prompt_version = ? AND model = ? AND settings = ? AND supported = 1 "
        "ORDER BY id DESC LIMIT 1",
        (question_id, tidied_answer, prompt_version, model, settings),
    ).fetchone()


def save_ask(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    question: str,
    outcome: str,
    answer: "BookAnswer | None",
    shown_ids: list[int],
    searches: int,
    search_prompt_version: str,
    answer_prompt_version: str | None,
    model: str,
) -> int:
    """Save one Ask the book question: what was asked, the answer, and how it ended.

    The arguments are keyword-only (the ``*``), since several are strings
    that would be easy to pass in the wrong order.

    Args:
        conn: An open connection.
        session_id: The study session (or the ``scripts/ask.py`` run).
        question: Your question, exactly as typed.
        outcome: "answered", "no_support" or "not_covered".
        answer: The LLM's BookAnswer, saved whole as JSON, or None when no
            answer call ran.
        shown_ids: The passage ids the searches handed out.
        searches: How many searches ran.
        search_prompt_version: The version of ``prompts/ask_book.md``.
        answer_prompt_version: The version of ``prompts/ask_answer.md``, or
            None when no answer call ran.
        model: The Ask the book model.

    Returns:
        The new row's id.
    """
    with conn:
        cursor = conn.execute(
            "INSERT INTO asks (session_id, question, outcome, answer, shown_ids, searches, "
            "search_prompt_version, answer_prompt_version, model) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                question,
                outcome,
                # model_dump_json() turns the whole BookAnswer into one JSON string.
                answer.model_dump_json() if answer is not None else None,
                json.dumps(shown_ids),
                searches,
                search_prompt_version,
                answer_prompt_version,
                model,
            ),
        )
    return cursor.lastrowid


def get_attempt(conn: sqlite3.Connection, attempt_id: int) -> sqlite3.Row:
    """Return one graded answer by its id.

    ``tutor.feedback`` reads it to compare your grade with the tutor's
    before saving a mark.

    Args:
        conn: An open connection.
        attempt_id: The attempt's id, e.g. ``GradedAnswer.attempt_id``.

    Returns:
        The attempt's row, with the columns of the attempts table.

    Raises:
        ValueError: If no attempt has that id.
    """
    row = conn.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
    # fetchone() gives None when no row matched.
    if row is None:
        raise ValueError(f"No attempt has the id {attempt_id}.")
    return row


def attempt_question_type(conn: sqlite3.Connection, attempt_id: int) -> str:
    """Say whether an attempt answered a typed question or a multiple-choice one.

    Args:
        conn: An open connection.
        attempt_id: The attempt.

    Returns:
        ``"typed"`` or ``"mc"``: the type of its question.

    Raises:
        ValueError: If no attempt has that id.
    """
    return get_question(conn, get_attempt(conn, attempt_id)["question_id"])["type"]


def save_mark(
    conn: sqlite3.Connection, attempt_id: int, your_verdict: str | None, sampled: bool = False
) -> None:
    """Save your verdict on one attempt's grade, replacing any mark it already has.

    M3 concepts "Capturing your feedback" and "Measuring the grader".
    ``tutor.feedback.correct_grade()`` decides what to pass: your verdict
    when it differs from the tutor's, or ``None`` when you agree with the
    tutor.

    Args:
        conn: An open connection.
        attempt_id: The attempt whose grade you're marking.
        your_verdict: Your verdict ("correct", "partly correct" or
            "incorrect"), or ``None`` to agree with the tutor's.
        sampled: True when this is your answer to "Is this grade right?",
            asked because the grade is in the grading report's fixed sample;
            False (the default) when you chose to correct the grade yourself.

    Raises:
        sqlite3.IntegrityError: If no attempt has that id (the foreign key).
    """
    # An "upsert": INSERT a new row, but if one already exists for this
    # attempt_id (the UNIQUE column), "ON CONFLICT ... DO UPDATE" changes
    # that row instead of failing. "excluded" is SQLite's name for the row
    # that was about to be inserted.
    #
    # sampled can only go from 0 to 1, never back: MAX() of the saved value
    # and the new one. So a grade from the fixed sample stays sampled when
    # you change your mind about it later with "Grade is wrong" (which
    # passes sampled=False), and the report keeps counting your latest
    # verdict on it.
    with conn:
        conn.execute(
            "INSERT INTO marks (attempt_id, agrees, your_verdict, sampled) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (attempt_id) DO UPDATE SET agrees = excluded.agrees, "
            "your_verdict = excluded.your_verdict, "
            "sampled = MAX(marks.sampled, excluded.sampled), marked_at = CURRENT_TIMESTAMP",
            # int(True) is 1: you agree exactly when there's no verdict of yours.
            (attempt_id, int(your_verdict is None), your_verdict, int(sampled)),
        )


def find_marked_attempt(
    conn: sqlite3.Connection, question_id: int, tidied_answer: str
) -> sqlite3.Row | None:
    """Find an earlier attempt with exactly this answer to this question that you gave your grade.

    The first half of the same-answer check (PLAN.md › Same answer, same
    grade: "your corrected grade wins"). Unlike ``find_attempt()``, the
    prompt version, the model and its settings aren't part of the match,
    and neither is ``supported``: your grade is a judgement about the
    answer, not about the grader, so it outlives a change to the grader and
    stands even where the tutor's quotes failed. The answers are still
    compared character by character, after tidying.

    Args:
        conn: An open connection.
        question_id: The question being answered.
        tidied_answer: The answer, tidied by ``tidy_answer()``.

    Returns:
        The attempt's row plus ``your_verdict`` from its mark, for the most
        recently marked match; ``None`` if there is none.
    """
    # The JOIN keeps only attempts that have a mark. "your_verdict IS NOT
    # NULL" keeps only marks that disagree (an agreeing mark adds nothing:
    # the tutor's grade stands, and find_attempt() finds it). Newest mark
    # first; the attempt's id breaks a tie within the same second.
    return conn.execute(
        "SELECT attempts.*, marks.your_verdict FROM attempts "
        "JOIN marks ON marks.attempt_id = attempts.id "
        "WHERE attempts.question_id = ? AND attempts.tidied_answer = ? "
        "AND marks.your_verdict IS NOT NULL "
        "ORDER BY marks.marked_at DESC, attempts.id DESC LIMIT 1",
        (question_id, tidied_answer),
    ).fetchone()


def get_mark(conn: sqlite3.Connection, attempt_id: int) -> sqlite3.Row | None:
    """Return the mark on one attempt, or None if it has none.

    Args:
        conn: An open connection.
        attempt_id: The attempt.

    Returns:
        The mark's row (``agrees``, ``your_verdict``, ``sampled`` …), or
        ``None``: an attempt with no mark is the normal case.
    """
    return conn.execute("SELECT * FROM marks WHERE attempt_id = ?", (attempt_id,)).fetchone()


def save_flag(conn: sqlite3.Connection, question_id: int, reason: str, note: str | None) -> None:
    """Flag a question, replacing any flag it already has.

    M3 concept "Capturing your feedback". ``tutor.feedback.flag_question()``
    checks the reason first. From now on ``next_unused_question()`` leaves
    the question out of the pool.

    Args:
        conn: An open connection.
        question_id: The question you flagged.
        reason: One of ``tutor.feedback.FLAG_REASONS``' keys.
        note: What you typed, or ``None``.

    Raises:
        sqlite3.IntegrityError: If no question has that id (the foreign key).
    """
    # The same upsert as save_mark(), keyed on the UNIQUE question_id.
    with conn:
        conn.execute(
            "INSERT INTO flags (question_id, reason, note) VALUES (?, ?, ?) "
            "ON CONFLICT (question_id) DO UPDATE SET reason = excluded.reason, "
            "note = excluded.note, flagged_at = CURRENT_TIMESTAMP",
            (question_id, reason, note),
        )


def get_flag(conn: sqlite3.Connection, question_id: int) -> sqlite3.Row | None:
    """Return the flag on one question, or None if it has none.

    Args:
        conn: An open connection.
        question_id: The question.

    Returns:
        The flag's row (``reason``, ``note`` …), or ``None``: an unflagged
        question is the normal case.
    """
    return conn.execute("SELECT * FROM flags WHERE question_id = ?", (question_id,)).fetchone()


# --- Scheduling (M4 concept "Scheduling with FSRS") ------------------------------------


def utc_text(moment: "datetime") -> str:
    """Write a moment the one way the cards and review_log tables store it.

    ``timespec="seconds"`` drops the fraction of a second, so every date has
    the same length and form, and SQLite, which compares these dates as plain
    text, puts them in the right order.

    Args:
        moment: A datetime in UTC, as FSRS uses.

    Returns:
        The moment as text, e.g. ``"2026-12-28T13:19:21+00:00"``.
    """
    return moment.isoformat(timespec="seconds")


def get_card(conn: sqlite3.Connection, passage_id: int) -> sqlite3.Row | None:
    """Return one passage's saved card, or None if it has none yet.

    Args:
        conn: An open connection.
        passage_id: The passage.

    Returns:
        The card's row (``card``, its JSON, and ``due``), or ``None``: a
        passage that hasn't been studied has no card.
    """
    return conn.execute("SELECT * FROM cards WHERE passage_id = ?", (passage_id,)).fetchone()


def save_card(conn: sqlite3.Connection, passage_id: int, card: "Card") -> None:
    """Save a passage's card, replacing the one it already has.

    Unlike the other functions here, this one doesn't commit (make its change
    permanent). A review writes two rows, the card and its line in the log,
    and either both must be saved or neither. So the caller puts
    ``save_card()`` and ``save_review()`` in one ``with conn:`` block, which
    commits at the end, or undoes both if anything in it fails.

    Args:
        conn: An open connection.
        passage_id: The passage the card belongs to.
        card: The FSRS card to save.

    Raises:
        sqlite3.IntegrityError: If no passage has that id (the foreign key).
    """
    # The same upsert as save_mark(), keyed on the passage's id.
    conn.execute(
        "INSERT INTO cards (passage_id, card, due) VALUES (?, ?, ?) "
        "ON CONFLICT (passage_id) DO UPDATE SET card = excluded.card, due = excluded.due",
        (passage_id, card.to_json(), utc_text(card.due)),
    )


def save_review(
    conn: sqlite3.Connection,
    passage_id: int,
    rating: "Rating",
    reviewed_at: "datetime",
    attempt_id: int,
) -> None:
    """Add one line to the review log: the rating a passage got, when, and from which attempt.

    It doesn't commit, for the reason in ``save_card()``: the caller saves
    both in one ``with conn:`` block.

    Args:
        conn: An open connection.
        passage_id: The passage that was reviewed.
        rating: The rating FSRS was given.
        reviewed_at: When, in UTC: the same moment FSRS was given.
        attempt_id: The attempt the rating came from.

    Raises:
        sqlite3.IntegrityError: If the attempt already has a line in the log
            (UNIQUE), or no passage or attempt has that id (the foreign keys).
    """
    # Rating is an enum: a fixed set of named values. .name is the name as
    # text, e.g. "Hard", which reads better in the table than FSRS's number 2.
    conn.execute(
        "INSERT INTO review_log (passage_id, rating, reviewed_at, attempt_id) VALUES (?, ?, ?, ?)",
        (passage_id, rating.name, utc_text(reviewed_at), attempt_id),
    )


def list_due_dates(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return every studied passage's due date, the oldest first, leaving out skipped passages.

    ``tutor.picking`` splits this list at today: the passages due by now are
    waiting for review, and the first one after them is the next review.

    Args:
        conn: An open connection.

    Returns:
        One row per card: ``passage_id`` and ``due`` (the text ``utc_text()``
        writes). Passages due on the same day come in book order.
    """
    # Every due date is written the same way, so sorting the texts sorts the
    # dates. A studied passage can still be skipped later, when its pool runs
    # out and no new question passes its checks, so skips are left out here too.
    return conn.execute(
        "SELECT cards.passage_id, cards.due FROM cards "
        "JOIN passages ON passages.id = cards.passage_id "
        "WHERE NOT EXISTS ("
        "    SELECT 1 FROM skipped_passages "
        "    WHERE skipped_passages.passage_id = cards.passage_id"
        ") "
        "ORDER BY cards.due, passages.topic_id, passages.position"
    ).fetchall()


def list_unlogged_attempts(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """List every answer without a line in the review log, oldest first.

    ``schedule_missed_answers()`` looks through them for answers that never
    reached Next or Stop. The others are here for a reason: today's may still
    be open in a tab, a flagged question or a missing grade gives no rating,
    and a second answer on the same day doesn't count.

    Args:
        conn: An open connection.

    Returns:
        Rows of the attempts table; an empty list if every answer is logged.
    """
    # Ids grow with every new row, so ordering by id gives the order you
    # answered in, even for two answers in the same second.
    return conn.execute(
        "SELECT * FROM attempts "
        "WHERE NOT EXISTS ("
        "    SELECT 1 FROM review_log WHERE review_log.attempt_id = attempts.id"
        ") "
        "ORDER BY id"
    ).fetchall()


def list_reviews(conn: sqlite3.Connection, passage_id: int) -> list[sqlite3.Row]:
    """List one passage's lines in the review log, oldest first.

    Args:
        conn: An open connection.
        passage_id: The passage.

    Returns:
        One row per rating (``rating``, ``reviewed_at``, ``attempt_id`` …);
        an empty list if it was never rated.
    """
    return conn.execute(
        "SELECT * FROM review_log WHERE passage_id = ? ORDER BY id", (passage_id,)
    ).fetchall()


# --- The grading report (M3 concept "Measuring the grader") ----------------------------


def supported_attempt_number(conn: sqlite3.Connection, attempt_id: int) -> int:
    """Return a supported typed attempt's place among all of them: 1st, 2nd, 3rd and on.

    ``tutor.feedback.is_sampled()`` asks "Is this grade right?" when this
    number is a multiple of 4. Counting rows of the attempts table, instead
    of keeping a counter somewhere, means the count needs no table of its
    own and is the same after a server restart.

    Multiple-choice attempts aren't counted (M3 concept "Multiple-choice
    questions"): code graded them, and the sample measures the LLM grader.

    Args:
        conn: An open connection.
        attempt_id: A supported attempt (its quotes checked out) at a typed question.

    Returns:
        How many supported typed attempts have an id up to and including this one.
        Ids only grow, so that's this attempt's place in the order they were
        saved.

    Raises:
        ValueError: If no attempt has that id, its quotes didn't check out
            (an unsupported grade has no place in the count), or it's a
            multiple-choice one.
    """
    # get_attempt() raises ValueError for an id that matches nothing.
    if not get_attempt(conn, attempt_id)["supported"]:
        raise ValueError(f"Attempt {attempt_id} isn't supported, so it isn't counted.")
    if attempt_question_type(conn, attempt_id) != "typed":
        raise ValueError(f"Attempt {attempt_id} is multiple choice, so it isn't counted.")
    # COUNT(*) counts the rows the WHERE keeps; fetchone()[0] is that number.
    # The JOIN puts each attempt next to its question, which holds the type.
    return conn.execute(
        "SELECT COUNT(*) FROM attempts JOIN questions ON questions.id = attempts.question_id "
        "WHERE questions.type = 'typed' AND attempts.supported = 1 AND attempts.id <= ?",
        (attempt_id,),
    ).fetchone()[0]


def sampled_grade_pairs(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Return every sampled grade as a pair: (the tutor's verdict, your verdict).

    Only marks with ``sampled = 1``: the grades the tutor asked you about,
    whatever you thought of them. Grades you chose to correct yourself are
    left out, because you mostly correct the wrong ones, which would make
    the grader look worse than it is.

    Args:
        conn: An open connection.

    Returns:
        One pair per sampled grade, oldest first, e.g. ``("correct",
        "partly correct")``. When you agreed, both halves are the tutor's
        verdict: an agreeing mark stores no verdict of yours (NULL), and
        ``COALESCE()`` swaps that NULL for the tutor's. An empty list when
        nothing has been sampled yet.
    """
    # The JOIN puts each mark next to its attempt, which holds the tutor's
    # verdict. COALESCE(a, b) gives a, or b when a is NULL. Your latest
    # verdict counts: changing your mind later updates the same mark.
    rows = conn.execute(
        "SELECT attempts.verdict, COALESCE(marks.your_verdict, attempts.verdict) "
        "FROM marks JOIN attempts ON attempts.id = marks.attempt_id "
        "WHERE marks.sampled = 1 ORDER BY marks.id"
    )
    # Each row has two columns, so unpacking it gives the pair.
    return [(tutor_verdict, your_verdict) for tutor_verdict, your_verdict in rows]


def count_own_corrections(conn: sqlite3.Connection) -> int:
    """Count the grades you corrected yourself, outside the fixed sample.

    The report shows this number on its own, next to the agreement, never
    mixed into it (see ``sampled_grade_pairs()``).

    Args:
        conn: An open connection.

    Returns:
        How many marks have ``sampled = 0`` and a verdict of yours. A mark
        that agrees (you took a correction back) isn't a correction.
    """
    return conn.execute(
        "SELECT COUNT(*) FROM marks WHERE sampled = 0 AND your_verdict IS NOT NULL"
    ).fetchone()[0]


def count_flags_by_reason(conn: sqlite3.Connection) -> dict[str, int]:
    """Count the flagged questions for each flag reason.

    Args:
        conn: An open connection.

    Returns:
        The reason's saved id → how many questions carry it, e.g.
        ``{"ambiguous": 2, "messy_text": 1}``. A reason nobody used isn't in
        the dict; ``tutor.report.build_report()`` fills in the zeros.
    """
    # GROUP BY makes one group per distinct reason, and COUNT(*) counts the
    # rows in each. Each question has at most one flag (UNIQUE question_id),
    # so rows and questions are the same count.
    rows = conn.execute("SELECT reason, COUNT(*) FROM flags GROUP BY reason")
    return {reason: count for reason, count in rows}


def count_asked_questions(conn: sqlite3.Connection) -> int:
    """Count the questions you've been asked: the ones marked used.

    The report divides the flagged questions by this number. You can only
    flag a question you've seen, so the questions written but never asked
    aren't counted.

    Args:
        conn: An open connection.

    Returns:
        How many questions have ``used = 1``.
    """
    return conn.execute("SELECT COUNT(*) FROM questions WHERE used = 1").fetchone()[0]
