"""Your feedback on a turn: "Grade is wrong" with your grade, and "Flag" with one of 4 reasons.

M3 concept "Capturing your feedback". Both happen at the pause after a grade
(PLAN.md › Pausing for your answer), so whatever reads the grade afterwards
(M4's scheduling) always gets your final one.

- **Grade is wrong** saves your verdict on the turn's *attempt*, in the
  marks table. The same-answer check reads it first (``grade_answer()``,
  step 2a), so the same answer to the same question gets your grade from
  then on. On a turn whose grade wasn't supported ("I couldn't find
  support for this grade") there's no tutor grade to call wrong, so the
  page calls it "Give your grade", and it works the same way.
- **Flag** saves a reason (and an optional note) on the turn's *question*,
  in the flags table. A flagged question leaves the pool
  (``next_unused_question()``). The reasons are PLAN.md's (How the tutor
  behaves › Flag reasons); "messy formula/code" feeds the check on whether
  to switch to the book's Markdown files.

A mark belongs to the attempt and a flag to the question because they judge
different things: a mark judges how one answer was graded; a flag judges
the question itself, whoever answers it.

**The fixed sample** (M3 concept "Measuring the grader"). The grades you
correct on your own are mostly the wrong ones, so they can't say how often
the grader is right. So on every 4th grade (``is_sampled()``) the tutor asks
"Is this grade right?" and waits for your answer before you move on. You
pick the grade you'd give (``sample_choices()``); the tutor's own verdict
means you agree. The answer is saved as a mark with ``sampled = 1``, and
the grading report (``tutor.report``) reads only those marks. The sample is
fixed because it's chosen before you've said anything about the grade: it
can't lean towards the grades you'd want to correct.

**Multiple choice** (M3 concept "Multiple-choice questions"). Code grades a
pick by comparing it with the stored right option, so there's no judgement
of the LLM's to measure or correct: those grades are never sampled, and
"Grade is wrong" doesn't apply. If the stored option is itself wrong, the
*question* is bad, and a flag says so.

This module only checks what it's given and saves it; it has no LLM call.
The study loop's ``save_feedback`` step calls it, and its ``show`` step
calls ``is_sampled()``.
"""

import sqlite3
from typing import get_args

from tutor.db import (
    attempt_question_type,
    get_attempt,
    save_flag,
    save_mark,
    supported_attempt_number,
)
from tutor.grading import GradedAnswer, Verdict

SAMPLE_EVERY = 4
"""Every 4th supported grade is in the grading report's fixed sample
(PLAN.md › Roadmap › M3 "Measuring the grader"). At about 1 grade in 4, 10
sampled grades (the report's minimum) take about 40 graded answers."""

VERDICTS: tuple[str, ...] = get_args(Verdict)
"""The three verdicts, in the order the grade picker lists them: ("correct",
"partly correct", "incorrect"). ``get_args`` reads them out of the
``Verdict`` type that ``Grade`` uses, so there's one list, not two."""

FLAG_REASONS: dict[str, str] = {
    "not_answerable": "Not answerable from the passage",
    "ambiguous": "Ambiguous",
    "incorrect": "Incorrect",
    "messy_text": "Messy formula or code",
}
"""The 4 flag reasons: the short id saved in the flags table → the label the
page and the terminal show. Python dicts keep their insertion order, so the
reasons are always listed in this order."""


def grade_choices(tutor_verdict: str | None, your_verdict: str | None) -> list[str]:
    """List the verdicts the grade picker offers: every one except the grade now in force.

    Picking the grade already shown would change nothing, so it's left out.
    Taking a correction back is still possible: once you've given your grade,
    the tutor's own verdict is back in the list.

    Args:
        tutor_verdict: The tutor's verdict, or ``None`` when its grade wasn't
            supported (then all three are offered, unless you gave one).
        your_verdict: Your verdict, or ``None`` if you haven't given one.

    Returns:
        Two verdicts, or all three when no grade is in force, in
        ``VERDICTS`` order.
    """
    # Yours wins when there is one, else the tutor's (None if unsupported).
    in_force = your_verdict if your_verdict is not None else tutor_verdict
    return [verdict for verdict in VERDICTS if verdict != in_force]


def is_sampled(conn: sqlite3.Connection, result: GradedAnswer) -> bool:
    """Say whether a turn's grade is in the grading report's fixed sample: every 4th one.

    Only a fresh grade whose quotes checked out can be sampled:

    - A reused grade is an earlier attempt shown again (the same answer sent
      twice), so it already had its chance to be sampled.
    - An unsupported grade isn't shown ("I couldn't find support for this
      grade"), so there's no tutor verdict to agree or disagree with.
    - A multiple-choice grade is a comparison made by code, so it says
      nothing about the LLM grader.

    The rest are counted in the order they were saved, and the 4th, 8th,
    12th … are sampled. The rule never looks at the grade itself, which is
    what keeps the sample fair.

    Args:
        conn: An open connection.
        result: What ``grade_answer()`` handed back for the turn.

    Returns:
        True if the tutor should ask "Is this grade right?" for this grade.

    Raises:
        ValueError: If ``result`` says it's a fresh, supported grade but its
            attempt isn't in the attempts table as one.
    """
    if result.reused or not result.supported:
        return False
    if attempt_question_type(conn, result.attempt_id) != "typed":
        return False
    # "%" is the remainder after dividing: 8 % 4 == 0, so the 8th is sampled.
    return supported_attempt_number(conn, result.attempt_id) % SAMPLE_EVERY == 0


def sample_choices(tutor_verdict: str) -> list[tuple[str, str]]:
    """List the answers to "Is this grade right?": one per verdict, the tutor's meaning yes.

    You pick the grade you'd give. Picking the tutor's own verdict means you
    agree, so ``correct_grade()`` saves an agreeing mark for it.

    Args:
        tutor_verdict: The tutor's verdict on the sampled grade.

    Returns:
        ``(label, verdict)`` pairs in ``VERDICTS`` order, e.g. for "partly
        correct": ``[("No: it's correct", "correct"), ("Yes: partly correct
        is right", "partly correct"), ("No: it's incorrect", "incorrect")]``.
        The page shows the labels and sends back the verdict; the terminal
        numbers the labels.
    """
    return [
        (f"Yes: {verdict} is right" if verdict == tutor_verdict else f"No: it's {verdict}", verdict)
        for verdict in VERDICTS
    ]


def correct_grade(
    conn: sqlite3.Connection, attempt_id: int, verdict: str, sampled: bool = False
) -> str | None:
    """Save your grade for one attempt ("Grade is wrong", "Give your grade" or the sample's ask).

    If the verdict you pick is the tutor's own (taking a correction back, or
    answering "yes" to "Is this grade right?"), the mark records that you
    agree, and the tutor's grade stands.

    Args:
        conn: An open connection.
        attempt_id: The turn's attempt (``GradedAnswer.attempt_id``). For a
            reused grade it's the earlier attempt, which is right: it holds
            the very same answer.
        verdict: Your verdict: "correct", "partly correct" or "incorrect".
        sampled: True when this answers "Is this grade right?" on a grade
            in the fixed sample (M3 concept "Measuring the grader"); the
            mark is then saved with ``sampled = 1``.

    Returns:
        Your verdict as it now stands, or ``None`` when you picked the
        tutor's own verdict (so the tutor's grade counts).

    Raises:
        ValueError: If ``verdict`` isn't one of the three, no attempt has
            that id, or the attempt is multiple choice. The page and the
            terminal never offer it there.
    """
    if verdict not in VERDICTS:
        raise ValueError(f"{verdict!r} isn't a verdict; expected one of {VERDICTS}.")
    if attempt_question_type(conn, attempt_id) != "typed":
        raise ValueError("A multiple-choice grade can't be corrected: flag the question instead.")
    attempt = get_attempt(conn, attempt_id)
    # The tutor's verdict only counts if its quotes checked out; an
    # unsupported grade was never shown, so there's nothing to agree with.
    agrees = bool(attempt["supported"]) and verdict == attempt["verdict"]
    your_verdict = None if agrees else verdict
    save_mark(conn, attempt_id, your_verdict, sampled)
    return your_verdict


def flag_question(
    conn: sqlite3.Connection, question_id: int, reason: str, note: str | None
) -> None:
    """Flag a question with one of the 4 reasons, so it's never asked again.

    Args:
        conn: An open connection.
        question_id: The turn's question.
        reason: One of ``FLAG_REASONS``' keys, e.g. "ambiguous".
        note: What you typed to explain it, or ``None``. Spaces around it
            are trimmed, and an empty note is saved as no note.

    Raises:
        ValueError: If ``reason`` isn't one of the 4.
        sqlite3.IntegrityError: If no question has that id.
    """
    if reason not in FLAG_REASONS:
        raise ValueError(f"{reason!r} isn't a flag reason; expected one of {list(FLAG_REASONS)}.")
    # "note and note.strip()" is "" or None for a missing or blank note;
    # "or None" turns both into None.
    note = (note and note.strip()) or None
    save_flag(conn, question_id, reason, note)
