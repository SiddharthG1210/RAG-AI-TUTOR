"""Check M3's "Done when" list on a copy of the database.

Run from the repo root, after ingesting chapter 1 and answering a few questions:

    uv run python scripts/check_m3.py

M3 concept "Checking M3's 'Done when' list". One command that says whether M3
is done, to run before tagging the release. It copies the database to a
temporary file and checks each goal (PLAN.md › Roadmap › M3 › "How M3 is
checked"), printing PASS or FAIL for each:

1. **Correcting a grade** changes what the same answer gets next time.
2. **A flagged question** is never asked again.
3. **The report after 10 sampled grades** shows the agreement, the grade
   table and the flags by reason.
4. **The regression set** holds at least 15 answers. This only counts them:
   ``scripts/regrade.py`` grades them, as a separate step before the release.
5. **Multiple choice**: 10 questions pass the quote check, and answering
   them makes no LLM call.

The chain, from the database file to the exit code:

    data/tutor.db
       │ main() copies the file and opens the copy
    a connection to the copy
       │ one check_…() function per goal, in the order above
    (status, detail) for each goal, e.g. ("PASS", "attempt 10: …")
       │ print_result()
    a PASS / FAIL line for each goal
       │ all of them "PASS"?
    exit code 0 (M3 is done) or 1 (it isn't)

**Why a copy:** the checks save marks, flags and made-up attempts. On the real
database those would change your grades, your question pool and your report.
The copy is deleted at the end, so ``data/tutor.db`` never sees them.

Goals 1 to 3 are about typed questions, so they pass over multiple-choice
ones: those share the questions and attempts tables, but code grades them, so
their grades are never corrected or sampled.

**LLM calls:** goal 5 writes the multiple-choice questions, usually in 4 or 5
real calls and never for more than 8 passages (a malformed answer is asked
for once more, so 16 calls at the very most). It waits 20 seconds between
passages, to stay under Groq's tokens-per-minute limit. Goal 1 adds 1 call
only when the database has no supported typed attempt (a grade whose quotes
checked out). It all needs the Groq key in ``.env``.
"""

import argparse
import json
import math
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

# regrade.py sits next to this file. When Python runs a script, it puts that
# script's own folder first in the list of places it imports from (sys.path),
# so a neighbouring script can be imported by its bare name. Importing it
# doesn't run its checks: they're behind its `if __name__ == "__main__"`.
from regrade import REGRESSION_SET

from tutor.api.ui import report_markdown
from tutor.db import connect, get_question, list_passages, next_unused_question, save_attempt
from tutor.feedback import FLAG_REASONS, VERDICTS, correct_grade, flag_question
from tutor.grading import Grade, grade_answer
from tutor.llm import FreeLimitReached, UnusableAnswer
from tutor.mc import grade_pick, load_options, write_mc_questions
from tutor.quotes import quote_in_passage
from tutor.report import MIN_SAMPLED, Report, build_report

PASS = "PASS"
FAIL = "FAIL"

Result = tuple[str, str]
"""What every goal function returns: ``(status, detail)``. The status is one of
the two constants above; the detail says what was seen, to judge it by. This
line is a type alias: a readable name for a type, with no effect at runtime."""

MIN_REGRESSION_ANSWERS = 15
"""How many answers the regression set needs (PLAN.md › Roadmap › M3 › Done when)."""

MC_NEEDED = 10
"""How many multiple-choice questions must pass (PLAN.md › Roadmap › M3 › Done when)."""

MC_MAX_PASSAGES = 8
"""The most passages goal 5 writes questions for. Each gives up to 3, so 4 are
enough when none fails; the cap stops a bad prompt from using up the free tier."""

MC_PAUSE_SECONDS = 20.0
"""The wait between two writes. One uses about 2,300 tokens, and Groq's free
tier allows gpt-oss-20b 8,000 a minute."""


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    ``argparse`` is Python's built-in command-line reader: it also writes the
    ``--help`` text and rejects options that don't exist.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description="Check M3's Done-when list.")
    parser.add_argument("--db", type=Path, default=Path("data/tutor.db"), help="the database")
    return parser.parse_args()


def print_result(goal: str, result: Result) -> None:
    """Print one goal's status, with what was seen under it.

    Args:
        goal: The goal, in a few words.
        result: The ``(status, detail)`` its check returned.
    """
    status, detail = result
    # f"{status:<4}" pads the status with spaces to 4 characters, the length
    # of "PASS" and "FAIL", so the goals and details line up in one column.
    print(f"{status:<4}  {goal}")
    print(f"{'':<4}  {detail}")


def count_llm_calls(conn: sqlite3.Connection) -> int:
    """Count the rows of the token log.

    Every LLM call goes through ``tutor.llm``, which logs one row for each. So
    if this number is the same before and after a step, the step made no call.

    Args:
        conn: The connection to the copy.

    Returns:
        How many calls the token log holds.
    """
    return conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0]


def newest_supported_attempt(conn: sqlite3.Connection) -> sqlite3.Row | None:
    """Return the newest typed attempt whose grade's quotes checked out, or None.

    Args:
        conn: The connection to the copy.

    Returns:
        The attempt's row, or ``None`` if there's no supported attempt yet.
    """
    return conn.execute(
        "SELECT attempts.* FROM attempts JOIN questions ON questions.id = attempts.question_id "
        "WHERE attempts.supported = 1 AND questions.type = 'typed' "
        "ORDER BY attempts.id DESC LIMIT 1"
    ).fetchone()


# --- The goals, one function each ------------------------------------------------------


def check_correction(conn: sqlite3.Connection) -> Result:
    """Goal 1: correcting a grade changes what the same answer gets next time.

    It takes a graded answer, saves a different verdict for it (what "Grade is
    wrong" does), then sends the very same answer again. The same-answer check
    inside ``grade_answer()`` should find your verdict and hand it back
    without asking the LLM.

    Args:
        conn: The connection to the copy.

    Returns:
        PASS if the answer comes back reused, with the new verdict, and the
        token log gained no row.
    """
    # 1. A graded answer to correct: the newest supported one.
    attempt = newest_supported_attempt(conn)
    if attempt is None:
        # None yet: grade one fresh answer (1 real LLM call). The question's
        # own key points, joined into one text, make a sensible answer.
        question = conn.execute(
            "SELECT * FROM questions WHERE type = 'typed' ORDER BY id LIMIT 1"
        ).fetchone()
        if question is None:
            return FAIL, "nothing to check on: the database has no typed questions yet"
        # key_points is stored as a JSON list, so json.loads turns it back into one.
        fresh = grade_answer(conn, question, " ".join(json.loads(question["key_points"])))
        attempt = conn.execute(
            "SELECT * FROM attempts WHERE id = ?", (fresh.attempt_id,)
        ).fetchone()
    question = conn.execute(
        "SELECT * FROM questions WHERE id = ?", (attempt["question_id"],)
    ).fetchone()

    # 2. A verdict that isn't the tutor's, and isn't one you already gave this
    #    attempt: otherwise the "change" would change nothing. There are 3
    #    verdicts and at most 2 are ruled out, so one is always left.
    mark = conn.execute(
        "SELECT your_verdict FROM marks WHERE attempt_id = ?", (attempt["id"],)
    ).fetchone()
    taken = {attempt["verdict"], mark["your_verdict"] if mark else None}
    new_verdict = next(verdict for verdict in VERDICTS if verdict not in taken)
    correct_grade(conn, attempt["id"], new_verdict)

    # 3. The same answer again, counting the LLM calls around it.
    before = count_llm_calls(conn)
    again = grade_answer(conn, question, attempt["answer"])
    calls = count_llm_calls(conn) - before

    passed = again.reused and again.your_verdict == new_verdict and calls == 0
    detail = (
        f"attempt {attempt['id']}: the tutor said {attempt['verdict']!r}, corrected to "
        f"{new_verdict!r}; sent again: reused {again.reused}, your verdict "
        f"{again.your_verdict!r}, {calls} LLM calls"
    )
    return (PASS if passed else FAIL), detail


def check_flag(conn: sqlite3.Connection) -> Result:
    """Goal 2: a flagged question is never asked again, even if its "used" mark is reset.

    It flags a passage's next question, marks all the passage's questions
    unused, then empties the pool the way studying does: take the next
    question, mark it used, repeat until none is left. The flagged one must
    never come up. At least one other question must, because an empty pool
    would also never hand back the flagged one, and that would prove nothing.

    Args:
        conn: The connection to the copy.

    Returns:
        PASS if other questions came back and the flagged one didn't.
    """
    # 1. A passage with something to ask (MIN(used) = 0: at least one question
    #    is unused) and at least 2 unflagged questions, so one is left after
    #    flagging. Typed ones only, because next_unused_question() hands out
    #    those. GROUP BY makes one group per passage; HAVING filters the
    #    groups, the way WHERE filters single rows.
    passage = conn.execute(
        "SELECT passage_id FROM questions "
        "WHERE type = 'typed' "
        "AND NOT EXISTS (SELECT 1 FROM flags WHERE flags.question_id = questions.id) "
        "GROUP BY passage_id HAVING COUNT(*) >= 2 AND MIN(used) = 0 "
        "ORDER BY passage_id LIMIT 1"
    ).fetchone()
    if passage is None:
        return FAIL, "nothing to check on: no passage has an unused question and another unflagged"
    passage_id = passage["passage_id"]

    # 2. Flag its next question, then reset every "used" mark of the passage.
    flagged = next_unused_question(conn, passage_id)
    if flagged is None:
        return FAIL, f"passage {passage_id} has an unused question, but none was handed out"
    flag_question(conn, flagged["id"], "ambiguous", "flagged by scripts/check_m3.py")
    # "with conn" commits the change, or rolls it back if anything fails.
    with conn:
        conn.execute("UPDATE questions SET used = 0 WHERE passage_id = ?", (passage_id,))

    # 3. Empty the pool. A for loop over the passage's question count, not
    #    "while True", so a broken next_unused_question() can't loop forever.
    total = conn.execute(
        "SELECT COUNT(*) FROM questions WHERE passage_id = ?", (passage_id,)
    ).fetchone()[0]
    handed_out: list[int] = []
    for _ in range(total):
        question = next_unused_question(conn, passage_id)
        if question is None:
            break
        handed_out.append(question["id"])
        with conn:
            conn.execute("UPDATE questions SET used = 1 WHERE id = ?", (question["id"],))

    passed = bool(handed_out) and flagged["id"] not in handed_out
    detail = (
        f"passage {passage_id}: flagged question {flagged['id']}, reset all {total} to unused; "
        f"handed out afterwards: {handed_out}"
    )
    return (PASS if passed else FAIL), detail


def add_made_up_attempts(conn: sqlite3.Connection, count: int) -> None:
    """Save made-up graded answers in the copy, so there are enough to sample.

    No LLM is involved: the ``Grade`` is filled in by hand. They count as
    supported because only supported grades can be sampled.

    Args:
        conn: The connection to the copy.
        count: How many to add.

    Raises:
        ValueError: If the database has no typed question to attach them to.
    """
    question = conn.execute(
        "SELECT id FROM questions WHERE type = 'typed' ORDER BY id LIMIT 1"
    ).fetchone()
    if question is None:
        raise ValueError("The database has no typed questions, so no attempt can be made up.")
    for number in range(count):
        # % is the remainder after dividing, so this walks through the 3
        # verdicts in turn: 0, 1, 2, 0, 1 …
        verdict = VERDICTS[number % len(VERDICTS)]
        grade = Grade(quotes=[], missing=[], wrong=[], extras=[], verdict=verdict)
        answer = f"made-up answer {number + 1}"
        save_attempt(
            conn,
            question["id"],
            session_id=None,
            answer=answer,
            tidied_answer=answer,
            grade=grade,
            supported=True,
            prompt_version="made-up",
            model="made-up",
            settings="made-up",
        )


def top_up_samples(conn: sqlite3.Connection, needed: int) -> int:
    """Turn ``needed`` more attempts into sampled grades: real ones first, then made-up ones.

    Every other one disagrees with the tutor. If they all agreed, the
    agreement would be 100% and only the table's diagonal would fill, so a
    report that mixed up its numbers could still look right.

    Args:
        conn: The connection to the copy.
        needed: How many sampled grades to add.

    Returns:
        How many of them are made-up attempts.
    """
    # The supported typed attempts that aren't sampled yet, newest first.
    # (correct_grade() refuses a multiple-choice one.)
    query = (
        "SELECT attempts.id, attempts.verdict FROM attempts "
        "JOIN questions ON questions.id = attempts.question_id "
        "WHERE attempts.supported = 1 AND questions.type = 'typed' "
        "AND attempts.id NOT IN (SELECT attempt_id FROM marks WHERE sampled = 1) "
        "ORDER BY attempts.id DESC LIMIT ?"
    )
    made_up = needed - len(conn.execute(query, (needed,)).fetchall())
    add_made_up_attempts(conn, made_up)

    # Ask again, now that there are enough, and answer "Is this grade right?"
    # for each, the way the study page does (sampled=True).
    for number, attempt in enumerate(conn.execute(query, (needed,)).fetchall()):
        tutor_verdict = attempt["verdict"]
        other_verdict = next(verdict for verdict in VERDICTS if verdict != tutor_verdict)
        yours = tutor_verdict if number % 2 == 0 else other_verdict
        correct_grade(conn, attempt["id"], yours, sampled=True)
    return made_up


def report_problems(report: Report) -> list[str]:
    """List everything wrong with a report that has enough sampled grades.

    Args:
        report: What ``build_report()`` built.

    Returns:
        One line per problem; an empty list when the report is right.
    """
    if report.agreement is None or report.grade_table is None:
        return [f"no agreement or grade table at {report.sampled} sampled grades"]

    problems = []
    # The grade table: 3 × 3 cells that add up to the sampled grades.
    cells = [count for row in report.grade_table.values() for count in row.values()]
    if len(cells) != 9 or sum(cells) != report.sampled:
        problems.append(f"{len(cells)} cells add up to {sum(cells)}, not {report.sampled}")

    # The agreement: from 0 to 1, and equal to the table's diagonal (where the
    # tutor's verdict and yours match) divided by the total. math.isclose
    # compares decimals safely: two routes to the same fraction can differ in
    # the last digit a computer stores.
    diagonal = sum(report.grade_table[verdict][verdict] for verdict in VERDICTS)
    if not 0 <= report.agreement <= 1:
        problems.append(f"the agreement is {report.agreement}, not from 0 to 1")
    if not math.isclose(report.agreement, diagonal / report.sampled):
        problems.append(f"the agreement is {report.agreement}, the diagonal says {diagonal}")

    # The flags: all 4 reasons, the unused ones included.
    if list(report.flags_by_reason) != list(FLAG_REASONS.values()):
        problems.append(f"the flag reasons listed are {list(report.flags_by_reason)}")

    # The page's text shows all three. Each expected line is built from the
    # report's own numbers, then looked for in the Markdown.
    markdown = report_markdown(report)
    expected = [f"Agreement: {report.agreement:.0%}"]
    for tutor_verdict, row in report.grade_table.items():
        counts = " | ".join(str(count) for count in row.values())
        expected.append(f"| **{tutor_verdict}** | {counts} |")
    expected += [f"| {label} | {count} |" for label, count in report.flags_by_reason.items()]
    problems += [f"the page doesn't show {text!r}" for text in expected if text not in markdown]
    return problems


def check_report(conn: sqlite3.Connection) -> Result:
    """Goal 3: from 10 sampled grades on, the report shows the agreement, the table and the flags.

    Args:
        conn: The connection to the copy.

    Returns:
        PASS if ``report_problems()`` finds nothing wrong. The detail also
        says how many sampled grades the real database has so far.
    """
    # Read before topping up, so this is still the real database's number:
    # goal 1's correction isn't a sampled mark, so it doesn't count here.
    real = build_report(conn).sampled
    needed = max(0, MIN_SAMPLED - real)
    made_up = top_up_samples(conn, needed)

    report = build_report(conn)
    problems = report_problems(report)
    so_far = (
        f"your database has {real} sampled grades so far (the report needs {MIN_SAMPLED}); "
        f"the copy got {needed} more, {made_up} of them made up"
    )
    if problems:
        return FAIL, f"{'; '.join(problems)} ({so_far})"
    return PASS, f"agreement {report.agreement:.0%} on {report.sampled} sampled grades; {so_far}"


def check_regression_set() -> Result:
    """Goal 4: the regression set holds at least 15 answers.

    It only counts them, so it needs no database and no LLM call.

    Returns:
        PASS at ``MIN_REGRESSION_ANSWERS`` or more. It fails until the M3
        concept "Growing the regression set" adds about 10 answers.
    """
    # Each question in the set carries several test answers: add them all up.
    count = sum(len(question.answers) for question in REGRESSION_SET)
    status = PASS if count >= MIN_REGRESSION_ANSWERS else FAIL
    return status, f"{count} answers, at least {MIN_REGRESSION_ANSWERS} needed"


def check_multiple_choice(conn: sqlite3.Connection) -> Result:
    """Goal 5: 10 multiple-choice questions pass the quote check, and answering them is free.

    It writes fresh questions on the copy (real LLM calls), checks each saved
    quote against its passage again, then answers each question twice: with
    the right option and with a wrong one. Both must get the right verdict,
    and the token log must not gain a row while answering.

    Args:
        conn: The connection to the copy.

    Returns:
        PASS if 10 questions hold up and answering them made no LLM call.
        FAIL otherwise, also when Groq's free limit stops the writing.
    """
    before = count_llm_calls(conn)
    try:
        question_ids, tried = write_mc_on_copy(conn)
    except FreeLimitReached as error:
        # Caught here, so the other goals' results are still printed.
        return FAIL, f"couldn't write the questions: {error}"
    writing_calls = count_llm_calls(conn) - before

    before = count_llm_calls(conn)
    problems = [problem for id_ in question_ids for problem in mc_problems(conn, id_)]
    answering_calls = count_llm_calls(conn) - before

    detail = (
        f"{len(question_ids)} questions kept from {tried} passages ({writing_calls} LLM calls "
        f"to write them); each answered right and wrong with {answering_calls} LLM calls"
    )
    if len(question_ids) < MC_NEEDED:
        problems.append(f"only {len(question_ids)} of {MC_NEEDED} questions")
    if answering_calls:
        problems.append("answering made LLM calls")
    if problems:
        return FAIL, f"{'; '.join(problems)} ({detail})"
    return PASS, detail


def write_mc_on_copy(conn: sqlite3.Connection) -> tuple[list[int], int]:
    """Write multiple-choice questions for passages across the chapter, until there are 10.

    Args:
        conn: The connection to the copy.

    Returns:
        The new questions' ids, at most ``MC_NEEDED``, and how many passages
        it took.

    Raises:
        FreeLimitReached: If Groq's free tier stops a call.
    """
    # The last id before writing: every id above it is a question written here.
    last_id = conn.execute("SELECT COALESCE(MAX(id), 0) FROM questions").fetchone()[0]
    passages = list_passages(conn)
    count = min(MC_MAX_PASSAGES, len(passages))
    kept = tried = 0
    for i in range(count):
        if kept >= MC_NEEDED:
            break
        if i > 0:
            time.sleep(MC_PAUSE_SECONDS)
        # Evenly spread: with 49 passages and 8 to pick, about every 6th one.
        passage = passages[i * len(passages) // count]
        tried += 1
        print(f"Writing multiple-choice questions: passage {tried}, {kept} kept so far …")
        try:
            kept += len(write_mc_questions(conn, passage))
        except UnusableAnswer:
            # The LLM's answer broke the schema. The study loop would try
            # again; here the next passage will do.
            continue
    rows = conn.execute(
        "SELECT id FROM questions WHERE type = 'mc' AND id > ? ORDER BY id LIMIT ?",
        (last_id, MC_NEEDED),
    )
    return [row["id"] for row in rows], tried


def mc_problems(conn: sqlite3.Connection, question_id: int) -> list[str]:
    """Check one saved multiple-choice question: its quote, and the grade of a right and wrong pick.

    Args:
        conn: The connection to the copy.
        question_id: The question.

    Returns:
        One line per problem; an empty list when the question holds up.
    """
    question = get_question(conn, question_id)
    text = conn.execute(
        "SELECT text FROM passages WHERE id = ?", (question["passage_id"],)
    ).fetchone()["text"]
    problems = []
    if not quote_in_passage(question["quote"], text):
        problems.append(f"question {question_id}: its quote isn't in the passage")
    right = question["correct_option"]
    # The option after the right one. "%" wraps round from the last to the first.
    wrong = (right + 1) % len(load_options(question))
    for pick, expected in ((right, "correct"), (wrong, "incorrect")):
        verdict = grade_pick(conn, question, pick).final_verdict
        if verdict != expected:
            problems.append(f"question {question_id}: pick {pick} got {verdict!r}")
    return problems


def main() -> None:
    """Run every goal on a copy of the database, and exit with 1 unless they all pass."""
    # Windows terminals sometimes can't print curly quotes in their default encoding.
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Ingest a chapter first: scripts/ingest.py --chapter 1")

    # A temporary folder for the copy, deleted when the "with" block ends.
    # ignore_cleanup_errors: on Windows an open file can't be deleted, and a
    # crash mustn't hide the real error.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        copy = Path(folder) / "tutor.db"
        shutil.copy2(args.db, copy)
        conn = connect(copy)
        try:
            calls_before = count_llm_calls(conn)
            # The goals share the copy, so they run in this order: the flag
            # goal 2 saves is then one of the flags goal 3's report counts.
            results = [
                ("correcting a grade changes the same answer's next grade", check_correction(conn)),
                ("a flagged question is never asked again", check_flag(conn)),
                (f"the report after {MIN_SAMPLED} sampled grades", check_report(conn)),
                ("the regression set is big enough", check_regression_set()),
                ("multiple choice", check_multiple_choice(conn)),
            ]
            calls = count_llm_calls(conn) - calls_before
        finally:
            # Close first: Windows can't delete a file that's still open.
            conn.close()

    for goal, result in results:
        print_result(goal, result)
    passed = sum(status == PASS for _, (status, _) in results)
    print(f"\n{passed} of {len(results)} goals passed. LLM calls made: {calls}.")
    # A non-zero exit code tells a shell (or CI) that M3 isn't done yet.
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
