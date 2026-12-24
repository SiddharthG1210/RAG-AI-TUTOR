"""List the skipped passages, with their text, to see what went wrong with each one.

Run from the repo root:

    uv run python scripts/list_skipped.py

A passage is skipped for good when no question about it passed its quote
check in 2 tries (M1 concept "Conditional edges"; PLAN.md › Quotes checked in
code). This prints each skipped passage in book order: its section, printed
pages, the reason, when it was skipped, and then its text, where the cause
usually shows (code or math that the PDF step turned into messy text, which
the LLM can't quote back exactly):

    Skipped passages: 1

    [passage 40] 1.3.1.2 Classification, pages 9–10
      Reason:  no question passed its quote check in 2 tries
      Skipped: 2026-12-24 10:31:07 UTC

        While regression models …

It only reads the database (one SELECT) and makes no LLM calls. With nothing
skipped, it prints one plain line saying so. To read another database, such
as a scratch copy:

    uv run python scripts/list_skipped.py --db scratch/tutor_copy.db
"""

import argparse
import sqlite3
import sys
import textwrap
from pathlib import Path

from tutor.db import connect, list_skipped_passages


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description="List the skipped passages, with their text.")
    parser.add_argument("--db", type=Path, default=Path("data/tutor.db"), help="the database")
    return parser.parse_args()


def pages(passage: sqlite3.Row) -> str:
    """Give a passage's printed pages: "page 9", or "pages 9–10" when it runs onto the next page.

    ``tutor.ask.page_range()`` does the same without the word, but importing
    ``tutor.ask`` pulls in search and the embedding library (fastembed), which
    this read-only listing doesn't need.

    Args:
        passage: A row from ``list_skipped_passages()``.

    Returns:
        The page or pages, with the word in front.
    """
    if passage["end_page_label"] == passage["page_label"]:
        return f"page {passage['page_label']}"
    return f"pages {passage['page_label']}–{passage['end_page_label']}"


def print_skipped(passage: sqlite3.Row) -> None:
    """Print one skipped passage: a header line, the reason and date, then its text.

    Args:
        passage: A row from ``list_skipped_passages()``.
    """
    print(f"[passage {passage['id']}] {passage['number']} {passage['title']}, {pages(passage)}")
    print(f"  Reason:  {passage['reason']}")
    # SQLite's CURRENT_TIMESTAMP, which filled in skipped_at, is always UTC.
    print(f"  Skipped: {passage['skipped_at']} UTC\n")
    # textwrap.indent() puts the spaces in front of every line that has text,
    # so the passage stands apart from the header lines. The text keeps its
    # own line breaks: the messy ones are often the clue.
    print(textwrap.indent(passage["text"], "    "))
    print()


def main() -> None:
    """Print every skipped passage, or one line saying there are none."""
    # Windows terminals sometimes can't print "–", "…" or PDF symbols in their default encoding.
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    # connect() would create an empty database, so check that there is one first.
    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Ingest a chapter first: scripts/ingest.py --chapter 1")

    conn = connect(args.db)
    try:
        skipped = list_skipped_passages(conn)
    finally:
        conn.close()

    if not skipped:
        print("No passage is skipped.")
        return
    print(f"Skipped passages: {len(skipped)}\n")
    for passage in skipped:
        print_skipped(passage)


if __name__ == "__main__":
    main()
