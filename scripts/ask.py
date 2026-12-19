"""Ask the book in the terminal: one question, every step of the agent loop, and the answer.

Run from the repo root, after ingesting chapter 1 (it needs the Groq key in ``.env``):

    uv run python scripts/ask.py "How is tagging different from classification?"

M2 concepts "The agent loop as a graph" and "Answers grounded in several
passages". This is the starter for Ask the book's loop
(``tutor/graph/agent.py``): it runs the loop on your question, then prints
what happened, step by step, from the finished chat, and the cited answer:

    1. LLM → search_book "tagging"
       search → [passage 23] 1.3.1.3 Tagging, pages 11–12
                [passage 16] 1.3.1 Supervised Learning, pages 7–8
    2. LLM → answers in text (not shown: the cited answer replaces it)
    3. Cited answer: answered
    ...
    LLM calls: 3 · tokens in 2716 · out 819

It works on the real ``data/tutor.db``, and writes the token log and one row
in the asks table. Each question makes up to 4 real LLM calls: up to 3 that
can order a search (none after the third search), and the cited answer
(none when no search found anything).
"""

import argparse
import json
import sqlite3
import sys
import uuid
from pathlib import Path

from tutor.db import connect, get_passage
from tutor.graph.agent import AgentState, ask_the_book, build_agent_graph, shown_answer
from tutor.graph.state import Context
from tutor.llm import FreeLimitReached, UnusableAnswer
from tutor.quotes import quote_in_passage


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description="Ask the book one question, in the terminal.")
    parser.add_argument("question", help='your question, e.g. "What is tagging?"')
    parser.add_argument("--db", type=Path, default=Path("data/tutor.db"), help="the database")
    return parser.parse_args()


def last_call_id(conn: sqlite3.Connection) -> int:
    """Where the token log ends right now, so the calls of this run can be counted afterwards.

    Args:
        conn: An open connection.

    Returns:
        The highest row id in ``llm_calls``, or 0 when it's empty.
    """
    return conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM llm_calls").fetchone()[0]


def calls_since(conn: sqlite3.Connection, after_id: int) -> tuple[int, int, int]:
    """Count the LLM calls and tokens logged after a point in the token log.

    Args:
        conn: An open connection.
        after_id: A row id from ``last_call_id()``.

    Returns:
        (calls, prompt tokens, completion tokens).
    """
    row = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0) "
        "FROM llm_calls WHERE rowid > ?",
        (after_id,),
    ).fetchone()
    return row[0], row[1], row[2]


def print_steps(state: AgentState) -> None:
    """Print the chat after the first two messages: each LLM move, and what each search found.

    Args:
        state: The final state from ``ask_the_book()``.
    """
    step = 0
    for message in state["messages"][2:]:
        if message["role"] == "assistant" and "tool_calls" in message:
            step += 1
            for call in message["tool_calls"]:
                query = json.loads(call["function"]["arguments"]).get("query")
                print(f"{step}. LLM → {call['function']['name']} {query!r}")
        elif message["role"] == "assistant":
            step += 1
            print(f"{step}. LLM → answers in text (not shown: the cited answer replaces it)")
        else:
            # A search result: its header lines name the passages; otherwise
            # it's a one-line message such as "nothing close enough".
            headers = [line for line in message["content"].splitlines() if line.startswith("[")]
            lines = headers or [message["content"]]
            print(f"   search → {lines[0]}")
            for line in lines[1:]:
                print(f"            {line}")


def print_answer(shown: dict) -> None:
    """Print how the question ended: the cited answer, or the message shown instead.

    Args:
        shown: What ``shown_answer()`` packed from the final state.
    """
    print(f"\nOutcome: {shown['kind']} (after {shown['searches']} searches)")
    if shown["kind"] != "answered":
        print(shown["message"])
        return
    print(f"\nAnswer:\n{shown['answer']}\n\nFrom the book:")
    for citation in shown["citations"]:
        print(f'  - {citation["section"]}, page {citation["pages"]}: "{citation["quote"]}"')


def print_citation_checks(conn: sqlite3.Connection, state: AgentState) -> None:
    """After "no support", print the LLM's answer and each citation with the check it failed.

    The page only says "I couldn't find support for this answer". Here you can
    see why: an id the searches never handed out, or a quote that isn't in its
    passage (often a paraphrase, or two sentences stitched together).

    Args:
        conn: An open connection, to read each cited passage.
        state: The final state from ``ask_the_book()``.
    """
    answer = state["answer"]
    print(f"\nThe LLM's answer (not shown on the page):\n{answer.answer}\n")
    for citation in answer.citations:
        if citation.passage_id not in state["shown_ids"]:
            check = "FAIL: this passage was never handed out"
        elif quote_in_passage(citation.quote, get_passage(conn, citation.passage_id)["text"]):
            check = "ok"
        else:
            check = "FAIL: the quote isn't in this passage"
        print(f'  [passage {citation.passage_id}] {check}: "{citation.quote}"')
    if not answer.citations:
        print("  FAIL: no citations at all")


def main() -> None:
    """Ask the book one question, print every step and the answer, then the calls and tokens."""
    # Windows terminals sometimes can't print "→" or curly quotes in their default encoding.
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    # connect() would create an empty database, so check that a chapter was ingested first.
    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Ingest a chapter first: scripts/ingest.py --chapter 1")

    conn = connect(args.db)
    try:
        before = last_call_id(conn)
        context = Context(conn=conn, session_id=uuid.uuid4().hex)
        print(f"Question: {args.question}\n")
        state = ask_the_book(build_agent_graph(), context, args.question)
        print_steps(state)
        print_answer(shown_answer(conn, state))
        if state["outcome"] == "no_support":
            print_citation_checks(conn, state)
        calls, tokens_in, tokens_out = calls_since(conn, before)
        print(f"\nLLM calls: {calls} · tokens in {tokens_in} · out {tokens_out}")
        print(f"Passages shown: {state['shown_ids']}")
    except FreeLimitReached:
        print("\nFree limit reached: Groq's free tier is used up for now. Try again later.")
    except UnusableAnswer as error:
        print(f"\nThe LLM's reply couldn't be used: {error}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
