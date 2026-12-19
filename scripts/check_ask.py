"""Check M2's "Done when" list for Ask the book, on a copy of the database.

Run from the repo root, after ingesting chapter 1 (it needs the Groq key in ``.env``):

    uv run python scripts/check_ask.py

M2 concept "Answers grounded in several passages". It copies the database to
a temporary file and checks each goal of M2's "Done when" (PLAN.md › Roadmap
› M2), printing PASS or FAIL for each:

1. **"How is tagging different from classification?"** gets an answer that
   cites passages from both topics (1.3.1.3 Tagging and 1.3.1.2
   Classification), with their pages. A real question: up to 4 LLM calls.
2. **"pizza recipes"** gets "the material doesn't cover this". A real
   question: up to 3 LLM calls (the searches find nothing, so no answer call).
3. **A fake LLM that keeps asking for searches** is stopped after 3. No real
   call: the LLM and the answer call are swapped for fakes.
4. **An answer whose citation quote isn't in its passage** shows "I couldn't
   find support for this answer". No real call: a fake answer cites a real
   passage with a made-up quote.
5. **The token log shows at most 4 LLM calls per question,** counted for
   the two real questions.

The exit code is 1 if any goal fails, so it can be run before tagging the
release. The copy is deleted at the end: the real ``data/tutor.db`` gets no
asks and no token log rows from this run. Groq's free tier allows 8K tokens a
minute per model, so the script waits a little between the two real
questions.
"""

import argparse
import shutil
import sqlite3
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from unittest import mock

from tutor import ask
from tutor.ask import NO_SUPPORT, NOT_COVERED, BookAnswer, Citation
from tutor.db import connect
from tutor.graph import agent
from tutor.graph.agent import (
    MAX_SEARCHES,
    AgentState,
    ask_the_book,
    build_agent_graph,
    shown_answer,
)
from tutor.graph.state import Context

TAGGING = "How is tagging different from classification?"
PIZZA = "pizza recipes"
MAX_CALLS = 4
"""The most LLM calls one question may make (PLAN.md › Ask the book)."""

PAUSE_SECONDS = 30
"""How long to wait between the two real questions, to stay under 8K tokens a minute."""


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description="Check M2's Done-when list for Ask the book.")
    parser.add_argument("--db", type=Path, default=Path("data/tutor.db"), help="the database")
    return parser.parse_args()


def report(goal: str, passed: bool, detail: str = "") -> bool:
    """Print one goal's result as PASS or FAIL, with a detail line if given.

    Args:
        goal: The goal, in a few words.
        passed: Whether it passed.
        detail: What was seen, to judge the result by.

    Returns:
        ``passed``, so the caller can collect the results.
    """
    print(f"{'PASS' if passed else 'FAIL'}  {goal}")
    if detail:
        print(f"      {detail}")
    return passed


def run_question(conn: sqlite3.Connection, question: str) -> tuple[AgentState, int]:
    """Ask one real question, and count the LLM calls it made in the token log.

    Args:
        conn: The connection to the copy.
        question: The question.

    Returns:
        The final state, and the number of LLM calls the question made.
    """
    before = conn.execute("SELECT COALESCE(MAX(id), 0) FROM llm_calls").fetchone()[0]
    context = Context(conn=conn, session_id=f"check-{uuid.uuid4().hex}")
    final = ask_the_book(build_agent_graph(), context, question)
    calls = conn.execute("SELECT COUNT(*) FROM llm_calls WHERE id > ?", (before,)).fetchone()[0]
    return final, calls


def print_answer(shown: dict) -> None:
    """Print the answer and its citations, or the message instead, indented under a goal.

    Args:
        shown: What ``shown_answer()`` packed.
    """
    if shown["kind"] != "answered":
        print(f"      {shown['kind']}: {shown['message']}")
        return
    print(f"      Answer: {shown['answer']}")
    for citation in shown["citations"]:
        print(f'      - {citation["section"]}, page {citation["pages"]}: "{citation["quote"]}"')


def check_tagging(conn: sqlite3.Connection) -> tuple[bool, int]:
    """Goal 1: the tagging question gets an answer citing both topics, with their pages.

    Args:
        conn: The connection to the copy.

    Returns:
        Whether it passed, and the LLM calls the question made.
    """
    final, calls = run_question(conn, TAGGING)
    shown = shown_answer(conn, final)
    print(f"\n  {TAGGING!r}: {final['searches_done']} searches, {calls} LLM calls")
    print_answer(shown)
    sections = [c["section"] for c in shown.get("citations", [])]
    both = any("Tagging" in s for s in sections) and any("Classification" in s for s in sections)
    passed = shown["kind"] == "answered" and both
    return report(
        "tagging vs classification cites both topics", passed, f"cited: {sections}"
    ), calls


def check_pizza(conn: sqlite3.Connection) -> tuple[bool, int]:
    """Goal 2: "pizza recipes" gets "the material doesn't cover this".

    Args:
        conn: The connection to the copy.

    Returns:
        Whether it passed, and the LLM calls the question made.
    """
    final, calls = run_question(conn, PIZZA)
    shown = shown_answer(conn, final)
    print(f"\n  {PIZZA!r}: {final['searches_done']} searches, {calls} LLM calls")
    print_answer(shown)
    passed = shown.get("message") == NOT_COVERED
    return report("pizza recipes isn't covered", passed, f"outcome: {shown['kind']}"), calls


def check_stops_after_3(conn: sqlite3.Connection) -> bool:
    """Goal 3: a fake LLM that keeps asking for searches is stopped after 3.

    The real searches run; only the LLM is fake. Each fake order searches for
    another chapter 1 topic, so the searches keep finding new passages.

    Args:
        conn: The connection to the copy.

    Returns:
        Whether it passed.
    """
    topics = iter(["tagging", "classification", "regression", "clustering", "gradient descent"])
    orders = 0

    def always_search(*args: Any, **kwargs: Any) -> dict:
        nonlocal orders
        orders += 1
        arguments = '{"query": "' + next(topics) + '"}'
        call = {"id": f"c{orders}", "type": "function"}
        call["function"] = {"name": "search_book", "arguments": arguments}
        return {"role": "assistant", "content": None, "tool_calls": [call]}

    fake_answer = BookAnswer(citations=[], answer="(fake)")
    with (
        mock.patch.object(agent, "complete_with_tools", always_search),
        mock.patch.object(agent, "write_book_answer", lambda *args: fake_answer),
    ):
        final = ask_the_book(build_agent_graph(), Context(conn, "check-fake"), TAGGING)
    passed = final["searches_done"] == MAX_SEARCHES and orders == MAX_SEARCHES
    detail = f"{orders} orders asked for, {final['searches_done']} searches run"
    print()
    return report("a fake LLM that keeps searching stops after 3", passed, detail)


def check_bad_quote(conn: sqlite3.Connection) -> bool:
    """Goal 4: an answer whose citation quote isn't in its passage shows "no support".

    The real loop runs one real search (the LLM is fake), then a fake answer
    cites the first passage it found with a quote that passage doesn't hold.
    The real citation check decides.

    Args:
        conn: The connection to the copy.

    Returns:
        Whether it passed.
    """
    replies = iter(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "search_book", "arguments": '{"query": "tagging"}'},
                    }
                ],
            },
            {"role": "assistant", "content": "done searching"},
        ]
    )

    def made_up_answer(conn: sqlite3.Connection, question: str, shown_ids: list[int]) -> Any:
        quote = "Tagging was invented in 1850 to sort pizza recipes."
        return BookAnswer(citations=[Citation(passage_id=shown_ids[0], quote=quote)], answer="…")

    with (
        mock.patch.object(agent, "complete_with_tools", lambda *args, **kwargs: next(replies)),
        mock.patch.object(agent, "write_book_answer", made_up_answer),
    ):
        final = ask_the_book(build_agent_graph(), Context(conn, "check-fake"), TAGGING)
    shown = shown_answer(conn, final)
    passed = shown.get("message") == NO_SUPPORT
    return report("a made-up citation quote shows no support", passed, f"shown: {shown['kind']}")


def main() -> None:
    """Run the five checks on a copy of the database, and exit with 1 if any fails."""
    # Windows terminals sometimes can't print "→" or curly quotes in their default encoding.
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Ingest a chapter first: scripts/ingest.py --chapter 1")
    # The check scripts read ask's prompts like the app does; this confirms
    # the answer prompt exists before any LLM call is made.
    ask.load_prompt("ask_answer")

    # A temporary folder for the copy. ignore_cleanup_errors: on Windows an
    # open file can't be deleted, and a crash mustn't hide the real error.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        copy = Path(folder) / "tutor.db"
        shutil.copy2(args.db, copy)
        conn = connect(copy)
        try:
            print("Real questions (Groq):")
            tagging_ok, tagging_calls = check_tagging(conn)
            time.sleep(PAUSE_SECONDS)  # stay under the tokens-per-minute limit
            pizza_ok, pizza_calls = check_pizza(conn)
            calls_ok = report(
                f"at most {MAX_CALLS} LLM calls per question",
                max(tagging_calls, pizza_calls) <= MAX_CALLS,
                f"tagging: {tagging_calls}, pizza: {pizza_calls}",
            )
            print("\nFake LLM (no Groq calls):")
            stop_ok = check_stops_after_3(conn)
            quote_ok = check_bad_quote(conn)
        finally:
            conn.close()

    results = [tagging_ok, pizza_ok, stop_ok, quote_ok, calls_ok]
    print(f"\n{sum(results)} of {len(results)} goals passed.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
