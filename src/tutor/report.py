"""The grading report: how often the tutor grades the way you would, and what you flagged.

M3 concept "Measuring the grader". The grader is an LLM judging your answers
("LLM as a judge"), and the only way to know how good a judge it is, is to
compare its verdicts with a human's on the same answers. You are that human.

**Why a fixed sample.** The grades you correct on your own ("Grade is
wrong") are mostly the wrong ones: you rarely click it to say "this one was
right". Counting only those would make the grader look worse than it is.
So the tutor asks "Is this grade right?" on every 4th grade, whatever the
grade (``tutor.feedback.is_sampled()``), and this report reads only those
answers. Which grades get asked is decided before you've said anything, so
the sample can't lean either way. The grades you corrected on your own are
still counted, but as one separate number.

**The chain** (``build_report()`` calls the steps in this order):

    the database
       │ 1. sampled_grade_pairs(): every sampled grade as (tutor's verdict, your verdict)
    [("correct", "correct"), ("correct", "partly correct"), …]
       │ 2. from 10 pairs on (MIN_SAMPLED):
       │      agreement():   the share of pairs whose two halves match
       │      grade_table(): how many pairs fall in each (tutor, you) cell
    0.8, {"correct": {"correct": 4, "partly correct": 1, "incorrect": 0}, …}
       │ 3. count_own_corrections(): grades you corrected outside the sample
       │ 4. count_flags_by_reason(): flags per reason, labelled, zeros filled in
       │ 5. count_asked_questions(): what "the share of questions flagged" divides by
    Report(sampled=10, agreement=0.8, grade_table=…, own_corrections=3, …)

The agreement and the table come from the same pairs, so they always fit
together: the agreement is the table's diagonal (the cells where the tutor
and you match) divided by its total.

This module has no LLM call and saves nothing: it only reads.
``tutor.api.ui`` shows the report on the page's "Grading report" tab, and
``scripts/report.py`` prints it in the terminal.
"""

import sqlite3
from dataclasses import dataclass

from tutor.db import (
    count_asked_questions,
    count_flags_by_reason,
    count_own_corrections,
    sampled_grade_pairs,
)
from tutor.feedback import FLAG_REASONS, VERDICTS

MIN_SAMPLED = 10
"""How many sampled grades the agreement and the grade table need before
they're shown. With 3 grades, one disagreement moves the agreement by 33
points, so a number that early would say more about luck than about the
grader. At 10, one disagreement moves it by 10."""


@dataclass(frozen=True)
class Report:
    """Everything the grading report shows, as plain values.

    A frozen dataclass, like ``GradedAnswer``: it never goes to or comes
    from the LLM, so it needs no Pydantic schema, and frozen means no code
    can change a field after it's built.

    Attributes:
        sampled: How many sampled grades you've answered.
        agreement: The share of sampled grades you agreed with, from 0.0 to
            1.0; ``None`` below ``MIN_SAMPLED`` sampled grades.
        grade_table: The tutor's verdict → your verdict → how many sampled
            grades, with every cell present (zeros included); ``None``
            below ``MIN_SAMPLED``.
        own_corrections: Grades you corrected yourself, outside the sample.
        flags_by_reason: Each flag reason's label → how many questions carry
            it, all 4 reasons in ``FLAG_REASONS`` order, zeros included.
        questions_asked: Questions you've been asked (marked used).
        questions_flagged: Questions you've flagged.
    """

    sampled: int
    agreement: float | None
    grade_table: dict[str, dict[str, int]] | None
    own_corrections: int
    flags_by_reason: dict[str, int]
    questions_asked: int
    questions_flagged: int

    @property
    def flagged_share(self) -> float | None:
        """The share of asked questions you flagged, from 0.0 to 1.0.

        Returns:
            ``questions_flagged / questions_asked``; ``None`` when no
            question has been asked yet, since there's nothing to divide by.
        """
        if self.questions_asked == 0:
            return None
        return self.questions_flagged / self.questions_asked


def agreement(pairs: list[tuple[str, str]]) -> float:
    """Work out the share of sampled grades where your verdict matches the tutor's.

    This is "raw agreement" (also called percent agreement): matches divided
    by the total. It treats every disagreement the same, whether "correct"
    vs. "partly correct" or "correct" vs. "incorrect"; the grade table shows
    which kind they were.

    Args:
        pairs: One ``(tutor's verdict, your verdict)`` pair per sampled
            grade, as ``sampled_grade_pairs()`` gives them.

    Returns:
        A number from 0.0 (you never agreed) to 1.0 (you always agreed),
        e.g. 0.8 for 8 matching pairs out of 10.

    Raises:
        ValueError: If ``pairs`` is empty: an agreement out of 0 grades
            would be a division by zero, not a number.
    """
    if not pairs:
        raise ValueError("No sampled grades: there's no agreement to work out.")
    # A pair matches when its two halves are the same verdict. sum() over a
    # generator of 1s counts them without building a list.
    matches = sum(1 for tutor_verdict, your_verdict in pairs if tutor_verdict == your_verdict)
    return matches / len(pairs)


def grade_table(pairs: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """Count the sampled grades in each cell of a 3×3 table: the tutor's verdict vs. yours.

    In machine learning this table is called a confusion matrix: rows are
    what the model said, columns what the reference (you) says. The
    diagonal holds the agreements; every other cell is one kind of
    disagreement, so it shows which way the grader errs. For example, a big
    "tutor: correct, you: partly correct" cell means it's too lenient.

    Args:
        pairs: One ``(tutor's verdict, your verdict)`` pair per sampled grade.

    Returns:
        The tutor's verdict → your verdict → count, with all 9 cells, in
        ``VERDICTS`` order, e.g. ``table["correct"]["partly correct"] == 1``.

    Raises:
        ValueError: If a pair holds something that isn't one of the 3
            verdicts.
    """
    # Start every cell at 0, so a cell nobody landed in still shows as 0.
    # A dict comprehension inside a dict comprehension: one inner dict
    # (your verdict → 0) per tutor verdict.
    table = {tutor_verdict: dict.fromkeys(VERDICTS, 0) for tutor_verdict in VERDICTS}
    for tutor_verdict, your_verdict in pairs:
        if tutor_verdict not in table or your_verdict not in table:
            raise ValueError(
                f"({tutor_verdict!r}, {your_verdict!r}) isn't a pair of verdicts; "
                f"expected two of {VERDICTS}."
            )
        table[tutor_verdict][your_verdict] += 1
    return table


def build_report(conn: sqlite3.Connection) -> Report:
    """Build the grading report: read the sampled grades and the flags, and work out the numbers.

    The wiring of the chain in this module's docstring: each step hands the
    next what it needs.

    Args:
        conn: An open connection.

    Returns:
        The report. Below ``MIN_SAMPLED`` sampled grades its ``agreement``
        and ``grade_table`` are ``None``; the counts are always there.
    """
    # 1. Every sampled grade, as (tutor's verdict, your verdict).
    pairs = sampled_grade_pairs(conn)

    # 2. The agreement and the grade table, only once there are enough.
    #    Below that they stay None, and the page says how many there are so far.
    enough = len(pairs) >= MIN_SAMPLED
    agreement_share = agreement(pairs) if enough else None
    table = grade_table(pairs) if enough else None

    # 3. The grades you corrected on your own: shown apart, never mixed in.
    own_corrections = count_own_corrections(conn)

    # 4. Flags per reason, by label, every reason listed: .get(reason, 0)
    #    gives 0 for a reason nobody used. FLAG_REASONS is in a fixed order,
    #    so the report always lists the reasons the same way.
    counts = count_flags_by_reason(conn)
    flags_by_reason = {label: counts.get(reason, 0) for reason, label in FLAG_REASONS.items()}

    # 5. What the share of questions flagged divides by: the questions asked.
    #    Each flagged question has one flag, so the flagged ones are the
    #    flags' total.
    return Report(
        sampled=len(pairs),
        agreement=agreement_share,
        grade_table=table,
        own_corrections=own_corrections,
        flags_by_reason=flags_by_reason,
        questions_asked=count_asked_questions(conn),
        questions_flagged=sum(counts.values()),
    )
