"""Print the grading report in the terminal: how often the tutor grades the way you would.

Run from the repo root:

    uv run python scripts/report.py

M3 concept "Measuring the grader". It prints the same report as the page's
"Grading report" tab (``tutor.report.build_report()``): the agreement on the
fixed sample (1 grade in every 4, which the tutor asks you about), the
tutor's grade vs. yours as a table, the grades you corrected on your own,
and the flags by reason. The agreement and the table show from 10 sampled
grades on.

It reads the real ``data/tutor.db`` and saves nothing. It makes no LLM call.
"""

import argparse
import sys
from pathlib import Path

from tutor.db import connect
from tutor.feedback import SAMPLE_EVERY
from tutor.report import MIN_SAMPLED, Report, build_report


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description="Print the grading report.")
    parser.add_argument("--db", type=Path, default=Path("data/tutor.db"), help="the database")
    return parser.parse_args()


def print_report(report: Report) -> None:
    """Print the report as plain lines, with the grade table lined up in columns.

    Args:
        report: What ``build_report()`` built.
    """
    print("Grading report")
    if report.agreement is None or report.grade_table is None:
        more = (MIN_SAMPLED - report.sampled) * SAMPLE_EVERY
        print(
            f"Agreement: {report.sampled} of {MIN_SAMPLED} sampled grades so far. It shows from "
            f"{MIN_SAMPLED} on (about {more} more graded answers)."
        )
    else:
        agreed = sum(report.grade_table[verdict][verdict] for verdict in report.grade_table)
        # ":.0%" formats 0.8 as "80%".
        print(f"Agreement: {report.agreement:.0%} ({agreed} of {report.sampled} sampled grades)")
        print()
        # f"{text:<16}" pads text with spaces to 16 characters (left-aligned);
        # ">" right-aligns. That lines the numbers up under their headings.
        verdicts = list(report.grade_table)
        print(f"{'Tutor ↓ / You →':<16}" + "".join(f"{verdict:>16}" for verdict in verdicts))
        for tutor_verdict, row in report.grade_table.items():
            print(f"{tutor_verdict:<16}" + "".join(f"{row[verdict]:>16}" for verdict in verdicts))
    print()
    print(f"Grades you corrected outside the sample: {report.own_corrections}")
    print()
    share = report.flagged_share
    share_text = f" ({share:.0%})" if share is not None else ""
    print(
        f"Flags: {report.questions_flagged} of {report.questions_asked} asked questions{share_text}"
    )
    for label, count in report.flags_by_reason.items():
        print(f"  {label:<34}{count}")


def main() -> None:
    """Build the report from the database and print it."""
    # Windows terminals sometimes can't print "↓" or "→" in their default encoding.
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    # connect() would create an empty database and report zeros, which would
    # look like a real (empty) result, so check the file is there first.
    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Ingest a chapter first: scripts/ingest.py --chapter 1")
    conn = connect(args.db)
    try:
        print_report(build_report(conn))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
