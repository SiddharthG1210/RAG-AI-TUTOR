"""Study in the terminal: question, your answer, the grade and the passage, then the next turn.

Run from the repo root, after ingesting chapter 1 (it needs the Groq key in ``.env``):

    uv run python scripts/study.py                      # asks: New passage, Review or a topic
    uv run python scripts/study.py --topic "gradient descent"
    uv run python scripts/study.py --answers mixed     # every 3rd question multiple choice

M1 concepts "The study loop: state, nodes, edges" and "Pausing for your
answer". This is the starter, and the caller of the graph. The graph stops at
each pause (``interrupt()``) and hands back what to show you; this script
shows it, reads what you type, and resumes the graph with it:

    pause "answer": it prints the question and reads your answer (or, for
                    multiple choice, the number of the option you pick)
    pause "next":   it prints what the turn shows (the grade and the passage,
                    or a message), then reads the next topic, n for New
                    passage, r for Review, "? your question" to ask the book,
                    w for "Grade is wrong", f to flag the question, or s to
                    stop

Before the first question it asks the same thing: a topic, n, r or s (M4
concept "New and Review"). ``--topic`` skips that. Both times it first prints
how many new passages are left and how many reviews are waiting. Enter on its
own only asks again: as the easiest key to press, it would soon be pressed
out of habit, and the other button forgotten.

A question for the book (M2 concept "Answers grounded in several passages")
runs Ask the book's agent, then the same pause comes round again with the
cited answer printed, so you can ask another or move on. Your grade (w) and
a flag (f) work the same way (M3 concept "Capturing your feedback"): the
loop saves them, and the same pause comes round again with a line saying
what was saved.

On 1 grade in every 4 (M3 concept "Measuring the grader"), the pause first
asks "Is this grade right?" and reads the grade you'd give before anything
else; the answer goes into the grading report (``scripts/report.py``).

``--answers`` picks what the whole session asks (M3 concept "Multiple-choice
questions"): typed (the default), mc or mixed. After a multiple-choice grade,
w isn't offered: code did the grading, so only the question can be flagged.

The browser page (``src/tutor/api/``) is the other caller: it hands out and
reads the same notes, one click at a time.

One run is one study session, with its own id. Unlike the check scripts, it
works on the real ``data/tutor.db``: the questions it writes, your attempts
(with the session id) and the questions' "used" marks are kept.

Each turn usually makes two real LLM calls: one to write a passage's
questions (only when its pool is empty) and one to grade your answer (none
when you send the same answer again). A passage whose questions fail is
written once more, and after a second failure it's skipped and another
passage is picked, so a bad passage adds up to 2 more calls. A multiple-choice
turn makes one call at most (writing the pool), and grading makes none; if
the pool fails twice, the turn asks a typed question instead. Each question
for the book adds up to 4 (up to 3 that can order a search, and the answer).
"""

import argparse
import sqlite3
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from tutor.db import connect
from tutor.feedback import FLAG_REASONS, SAMPLE_EVERY, sample_choices
from tutor.graph.build import build_graph
from tutor.graph.state import Context, utc_now
from tutor.llm import FreeLimitReached
from tutor.mc import ANSWER_TYPES
from tutor.picking import counts_at_start


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description="Study in the terminal, one turn after another.")
    parser.add_argument(
        "--topic",
        help='what to study first, e.g. "gradient descent"; it asks you if not given',
    )
    parser.add_argument(
        "--answers",
        choices=list(ANSWER_TYPES),
        default="typed",
        help="typed, multiple choice (mc), or mixed: every 3rd question multiple choice",
    )
    parser.add_argument("--db", type=Path, default=Path("data/tutor.db"), help="the database")
    return parser.parse_args()


def read_answer(label: str, question: str) -> str:
    """Show the question at pause 1 and read your answer, asking again until it isn't empty.

    ``grade_answer()`` refuses an empty answer, so asking again here means an
    empty answer never costs an LLM call.

    Args:
        label: "New passage" or "Review", from what the pause handed out.
        question: The question's text, from the same note.

    Returns:
        Your answer, as typed.
    """
    print(f"\n{label}\nQuestion: {question}")
    answer = input("Your answer: ")
    while not answer.strip():
        answer = input("Please type an answer: ")
    return answer


def read_pick(label: str, question: str, options: list[str]) -> int:
    """Show a multiple-choice question at pause 1 and read which option you pick.

    Args:
        label: "New passage" or "Review".
        question: The question's text.
        options: The 4 options, in order.

    Returns:
        The position of your pick, from 0.
    """
    print(f"\n{label}\nQuestion: {question}")
    return pick_one(options, "Your answer")


def print_shown(shown: dict) -> None:
    """At pause 2, print what the turn shows: the grade and the passage, or a message.

    ``shown`` is what the ``show`` or ``nothing_to_ask`` node packed (see their
    docstrings in ``tutor/graph/nodes.py`` for its keys). The page shows the
    same dict as boxes; this prints it as plain lines.

    Args:
        shown: ``note["shown"]``, from what the pause handed out.
    """
    print()
    # "no_support" and "nothing_to_ask" carry a message instead of a grade.
    if "message" in shown:
        print(shown["message"])
    if shown["kind"] == "graded":
        print(
            f"Verdict: {shown['verdict']}"
            + ("  (reused: you gave this answer before)" if shown["reused"] else "")
        )
    # Your own grade and a flag (M3); nothing_to_ask has neither key.
    print_feedback(shown)
    if shown["kind"] == "graded":
        # Multiple choice: every option, with why each wrong one is wrong.
        options = shown.get("options")
        for option in options or ():
            mark = "right" if option["why_wrong"] is None else "wrong"
            mine = " (your pick)" if option["picked"] else ""
            reason = f": {option['why_wrong']}" if option["why_wrong"] else ""
            print(f"  [{mark}] {option['text']}{mine}{reason}")
        # Each list prints only when it has something in it.
        for label, key in (
            ("Missing", "missing"),
            ("Wrong", "wrong"),
            ("Extras (no penalty)", "extras"),
            ("Based on", "quotes"),
        ):
            # The options above already say why your pick is wrong.
            if shown[key] and not (options and key == "wrong"):
                print(f"{label}:")
                for item in shown[key]:
                    print(f"  - {item}")
    # "nothing_to_ask" has no passage: none was picked.
    if "passage" in shown:
        passage = shown["passage"]
        print(f"\nThe passage: {passage['section']}, page {passage['pages']}\n")
        print(passage["text"])


def print_feedback(shown: dict) -> None:
    """Print your grade and the question's flag, if there are any (M3: your feedback).

    Args:
        shown: ``note["shown"]``; a ``nothing_to_ask`` one has no feedback keys,
            so ``.get()`` reads them.
    """
    if shown.get("your_verdict"):
        print(f"Your grade: {shown['your_verdict']} (it counts instead of the tutor's)")
    if shown.get("flag"):
        flag = shown["flag"]
        print(f"Flagged: {flag['reason']}" + (f" ({flag['note']})" if flag["note"] else ""))


def pick_one(options: list[str], prompt: str) -> int:
    """Print numbered options and read a number, asking again until it's one of them.

    Args:
        options: What to choose from, e.g. ``["correct", "incorrect"]``.
        prompt: The line to ask with, e.g. "Your grade".

    Returns:
        The index of the chosen option in ``options`` (0 for the first).
    """
    for number, option in enumerate(options, start=1):
        print(f"  {number}. {option}")
    line = input(f"{prompt} (1–{len(options)}): ").strip()
    # str.isdigit() is True only for a line of digits, so int() can't fail.
    while not (line.isdigit() and 1 <= int(line) <= len(options)):
        line = input(f"Please type a number from 1 to {len(options)}: ").strip()
    return int(line) - 1


def print_book_answer(book_answer: dict) -> None:
    """At pause 2, print the answer to your last question for the book, with its citations.

    Args:
        book_answer: ``note["book_answer"]``, what the ``ask_book`` node packed
            (see ``shown_answer()`` in ``tutor/graph/agent.py``).
    """
    print(f"\nYou asked: {book_answer['question']}")
    if book_answer["kind"] != "answered":
        # "no_support", "not_covered" or "failed": a message instead of an answer.
        print(book_answer["message"])
        return
    print(book_answer["answer"])
    print("From the book:")
    for citation in book_answer["citations"]:
        print(f'  - {citation["section"]}, page {citation["pages"]}: "{citation["quote"]}"')


def print_counts(counts: dict[str, int]) -> None:
    """Print how many new passages are left and how many reviews are waiting.

    Args:
        counts: ``{"new": ..., "reviews": ...}``, from ``counts_at_start()``
            or a "next" pause's note.
    """
    new, reviews = counts["new"], counts["reviews"]
    passages = "passage" if new == 1 else "passages"
    waiting = "review" if reviews == 1 else "reviews"
    print(f"\n{new} new {passages} left, {reviews} {waiting} waiting.")


def read_line(prompt: str) -> str:
    """Read one line, asking again until it isn't empty, so Enter on its own does nothing.

    Args:
        prompt: What to ask.

    Returns:
        The line, without spaces at its ends.
    """
    line = input(prompt).strip()
    while not line:
        line = input(prompt).strip()
    return line


def read_choice(line: str) -> dict[str, str | None]:
    """Turn a typed line into what to study: New passage (n), Review (r), or a topic.

    Args:
        line: What you typed; not empty.

    Returns:
        ``{"topic": ..., "button": ...}``, with one of the two set: the keys
        that start a session, and that a "next" pause's reply carries.
    """
    # .get() gives None for any other line, which is then a topic.
    button = {"n": "new", "r": "review"}.get(line.lower())
    return {"topic": None if button else line, "button": button}


def read_next(shown: dict, counts: dict[str, int]) -> dict:
    """At pause 2, read a topic, New passage (n), Review (r), a book question, feedback, or stop.

    Feedback (w for your grade, f for a flag) is offered only after a grade:
    with nothing to ask, there's no attempt or question to judge.

    Args:
        shown: ``note["shown"]``; its ``grade_choices`` say which grades w offers.
        counts: ``note["counts"]``, what's behind n and r.

    Returns:
        The reply ``wait_for_next`` expects: ``{"stop": ..., "topic": ...,
        "button": ...}`` with a topic or a button, ``"ask"`` with the
        question when the line starts with "?", or ``"grade"`` / ``"flag"``
        with your feedback.
    """
    print_counts(counts)
    can_give_feedback = shown["kind"] in ("graded", "no_support")
    # After "I couldn't find support for this grade" there's no tutor grade
    # to call wrong, so w gives your grade instead.
    w_label = "Grade is wrong" if shown["kind"] == "graded" else "give your grade"
    # After multiple choice there are no grades to choose from, so no w.
    can_regrade = can_give_feedback and bool(shown["grade_choices"])
    feedback_options = f'w for "{w_label}", ' if can_regrade else ""
    feedback_options += "f to flag the question, " if can_give_feedback else ""
    line = read_line(
        'Next: type a topic, n for New passage, r for Review, "? your question" to ask the book, '
        f"{feedback_options}or s to stop: "
    )
    if line.lower() == "s":
        return {"stop": True, "topic": None}
    if can_regrade and line.lower() == "w":
        choices = shown["grade_choices"]
        return {"stop": False, "topic": None, "grade": choices[pick_one(choices, "Your grade")]}
    if can_give_feedback and line.lower() == "f":
        # list(dict) gives its keys in order: the reason ids.
        reasons = list(FLAG_REASONS)
        reason = reasons[pick_one(list(FLAG_REASONS.values()), "Why")]
        note = input("A note (optional, Enter to skip): ").strip()
        return {"stop": False, "topic": None, "flag": {"reason": reason, "note": note or None}}
    # "?" first: a question for Ask the book. The rest of the line is the question.
    if line.startswith("?") and line[1:].strip():
        return {"stop": False, "topic": None, "ask": line[1:].strip()}
    # "**" copies the choice's two keys into the reply.
    return {"stop": False, **read_choice(line)}


def read_sample(shown: dict) -> dict:
    """At pause 2 on a sampled grade, ask "Is this grade right?" and read the grade you'd give.

    M3 concept "Measuring the grader". Nothing else is offered until it's
    answered: the study loop refuses any other reply while it's pending.

    Args:
        shown: ``note["shown"]``, with ``ask_agreement`` True and the
            tutor's ``verdict``.

    Returns:
        The reply ``wait_for_next`` expects, with your answer under
        ``"grade"``: the tutor's own verdict means you agree.
    """
    print(
        f"\nIs this grade right? 1 grade in every {SAMPLE_EVERY} is checked like this, "
        "to measure how often the tutor grades the way you would."
    )
    choices = sample_choices(shown["verdict"])
    # Number the labels; the pick's index finds its verdict.
    pick = pick_one([label for label, _verdict in choices], "The grade you'd give")
    return {"stop": False, "topic": None, "grade": choices[pick][1]}


def read_start(conn: sqlite3.Connection) -> dict[str, str | None] | None:
    """Before the first question, print what's behind each button and read what to study.

    Args:
        conn: The open connection to the tutor's database.

    Returns:
        ``{"topic": ..., "button": ...}``, or ``None`` if you stopped.
    """
    print_counts(counts_at_start(conn, utc_now()))
    line = read_line("Type a topic, n for New passage, r for Review, or s to stop: ")
    return None if line.lower() == "s" else read_choice(line)


def run_session(
    conn: sqlite3.Connection, choice: dict[str, str | None], answer_type: str = "typed"
) -> None:
    """Run one study session: start the graph, then resume it at every pause until it ends.

    Args:
        conn: The open connection to the tutor's database.
        choice: What the first turn studies: ``{"topic": ..., "button": ...}``.
        answer_type: What the session asks: "typed", "mc" or "mixed".
    """
    graph = build_graph()
    # A new id for each run: one run is one session. uuid4() makes a random
    # id that's practically never repeated; .hex is it as 32 letters/digits.
    session_id = uuid.uuid4().hex
    # The thread id tells the checkpointer which paused graph to save and
    # resume. Ours is the session id.
    config = {"configurable": {"thread_id": session_id}}
    # The context isn't saved with the state, so every call hands it over.
    context = Context(conn=conn, session_id=session_id)

    # Start: the graph runs until its first pause (or its end), then returns.
    start = {**choice, "answer_type": answer_type}
    result = graph.invoke(start, config, context=context)

    # The last reply, so that after feedback only a short line is printed.
    reply: object = None
    while "__interrupt__" in result:
        note = result["__interrupt__"][0].value
        if note["pause"] == "answer":
            # Only a multiple-choice question's note has options.
            if "options" in note:
                reply = read_pick(note["label"], note["question"], note["options"])
            else:
                reply = read_answer(note["label"], note["question"])
        else:
            # After a question for the book or your feedback, the same turn
            # comes round again: print only what's new, not the grade a
            # second time.
            if note.get("book_answer"):
                print_book_answer(note["book_answer"])
            elif isinstance(reply, dict) and ("grade" in reply or "flag" in reply):
                print("\nSaved.")
                print_feedback(note["shown"])
            else:
                print_shown(note["shown"])
            # A grade in the fixed sample is asked about first (M3).
            if note["shown"].get("ask_agreement"):
                reply = read_sample(note["shown"])
            else:
                reply = read_next(note["shown"], note["counts"])
        result = graph.invoke(Command(resume=reply), config, context=context)


def main() -> None:
    """Run one study session, and print "free limit reached" if Groq's free tier runs out."""
    # Windows terminals sometimes can't print curly quotes in their default encoding.
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    # connect() would create an empty database, which would only fail later
    # with a confusing message, so check that chapter 1 was ingested first.
    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Ingest a chapter first: scripts/ingest.py --chapter 1")

    conn = connect(args.db)
    try:
        choice = {"topic": args.topic, "button": None} if args.topic else read_start(conn)
        if choice is not None:
            run_session(conn, choice, args.answers)
    except FreeLimitReached:
        print("\nFree limit reached: Groq's free tier is used up for now. Try again later.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
