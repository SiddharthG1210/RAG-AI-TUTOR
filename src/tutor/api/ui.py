"""The study page: its boxes and buttons, what each click does, and what the screen shows.

M1 concept "API and UI". Gradio builds a web page from Python: each
component (``gr.Textbox``, ``gr.Button``, ``gr.Markdown``) is a box on the
page, and ``button.click(fn, inputs=..., outputs=...)`` says which Python
function a click calls, which boxes' values it receives, and which boxes its
return value fills. Gradio's own JavaScript in the browser sends the click to
the server and puts the returned values on the page. Only what a function
*returns* reaches the page; anything it prints stays in the server's window.

Every click takes the same path:

    click → a handler: on_study(), on_submit(), on_ask(), on_feedback() or on_stop()
      (the page opening counts as one: start_screen())
          → start_session() or resume_session() (session.py) → the pause note
          → screen_after() → a Screen: the whole page as plain values
          → render() (inside build_page) → the boxes' new values

``Screen`` sits between the graph and Gradio on purpose. The handlers deal
only in plain values (no Gradio objects), so the tests can check what each
click would show without a browser, and ``render()`` is the one place that
knows the boxes.

Submit is greyed out from the moment you click it until the grade is shown
(PLAN.md › Same answer, same grade): a second click while the first answer is
being graded would otherwise reach the LLM twice. Ask is greyed out the same
way while the book is searched.

After a turn, the "Ask the book" box (M2 concept "Answers grounded in several
passages") sends your question to the paused session. The study loop runs
Ask the book's agent and pauses again in the same place, so the grade and
the passage stay on screen, with the cited answer under them.

Under the grade, a "Your feedback" section (M3 concept "Capturing your
feedback") offers "Grade is wrong" with a grade picker (or "Give your grade"
when the tutor's grade wasn't supported) and "Flag" with the 4 reasons and
an optional note. Each sends its reply to the paused session the same way:
the study loop saves it and pauses again in the same place, and the grade
box then shows your grade and the flag.

On every 4th grade (M3 concept "Measuring the grader"), an "Is this grade
right?" section replaces everything under the grade: the feedback section,
Ask the book and the choice of what's next all wait until you answer it, so
the grading report's sample has no gaps. Your answer goes to the paused
session like "Save my grade", and the usual screen comes back.

**Multiple choice** (M3 concept "Multiple-choice questions"). The start
screen asks once per session whether the questions are typed, multiple choice
or mixed. A multiple-choice question shows its 4 options as round buttons in
place of the answer box. After the grade, every option is listed with why it's
wrong, and "Your feedback" offers only the flag, because code did the grading.

**New passage and Review** (M4 concept "New and Review"). Next to the topic
box, one button asks a passage you've never studied and the other asks the
one that has waited longest for review, each with how many are behind it. The
numbers change with every answer, so every screen that offers the choice
brings fresh ones: from the pause's note during a session, and from
``read_counts()`` on the start screen. A line above each question says
whether it's a new passage or a review.

A second tab, "Grading report", shows the report (``tutor.report``): it's
built afresh from the database each time you open the tab.
"""

from dataclasses import dataclass
from pathlib import Path

import gradio as gr
from langgraph.graph.state import CompiledStateGraph

from tutor.api.session import SessionLost, read_counts, resume_session, start_session
from tutor.db import connect
from tutor.feedback import FLAG_REASONS, SAMPLE_EVERY, sample_choices
from tutor.llm import FreeLimitReached
from tutor.mc import ANSWER_TYPES
from tutor.report import MIN_SAMPLED, Report, build_report

CREDIT = (
    "From [*Dive into Deep Learning*](https://d2l.ai) by Aston Zhang, Zachary C. Lipton, "
    "Mu Li and Alexander J. Smola, licensed under "
    "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)."
)
"""The book's credit, shown under every passage (PLAN.md › Citations)."""

START_PROMPT = "**What do you want to study?** Type a topic, or press New passage or Review."
NEXT_PROMPT = "**Next:** type a topic, press New passage or Review, or stop."

SESSION_ENDED = "Session ended."
FREE_LIMIT = "Free limit reached: Groq's free tier is used up for now. Try again later."
SESSION_LOST = "This session was lost when the server restarted."
SAMPLE_PROMPT = (
    f"**Is this grade right?** 1 grade in every {SAMPLE_EVERY} is checked like this, to measure "
    "how often the tutor grades the way you would (see the Grading report tab). "
    "Pick the grade you'd give to go on."
)


@dataclass(frozen=True)
class Screen:
    """What the page shows after a click, as plain values: no Gradio objects.

    ``render()`` turns it into the boxes' new values. A field left at its
    default hides its part of the page.

    Attributes:
        session_id: The session this tab is in, or ``None`` on the start
            screen (no session running).
        status: A line at the top, e.g. "Session ended.", or "" for none.
        label: The line above the question: "New passage" or "Review".
        question: The question's text, or ``None`` to hide the question, the
            answer box and Submit.
        answer: The text in the answer box.
        answering: True at the "answer" pause: the answer box can be typed in
            and Submit is shown. False after the grade: your answer stays,
            locked.
        result: Markdown for the grade, or for the message shown instead of
            one, or ``None`` to hide it.
        passage_label: The passage box's title, e.g. "The passage: 1.3.1.2
            Classification, page 23–24".
        passage: The passage's text, or ``None`` to hide it and the credit.
        choosing: True to show the topic box and the Study this topic / New
            passage / Review buttons (plus Stop, during a session). During a
            session it also shows the Ask the book box.
        new_left: The number on New passage: the passages left to study.
        waiting: The number on Review: the reviews waiting.
        book_answer: Markdown for the last Ask the book question: the cited
            answer, or the message shown instead. ``None`` hides it.
        grade_choices: The verdicts the grade picker offers, or ``None`` to
            hide the feedback section (no grade on this turn). A tuple, not
            a list, so the frozen Screen stays a fixed value.
        grade_label: The grade picker's title: "Grade is wrong? Your
            grade" after a grade, "Give your grade" when it wasn't supported.
        sample_choices: The answers to "Is this grade right?" as
            ``(label, verdict)`` pairs, or ``None`` to hide that section
            (the grade isn't in the sample, or you've answered). While it's
            shown, ``choosing`` is False, so the rest waits.
        options: A multiple-choice question's options, shown in place of the
            answer box, or ``None`` for a typed question.
        picked: The position of the option you picked, once it's graded.
    """

    session_id: str | None
    status: str = ""
    label: str = ""
    question: str | None = None
    answer: str = ""
    answering: bool = False
    result: str | None = None
    passage_label: str = ""
    passage: str | None = None
    choosing: bool = True
    new_left: int = 0
    waiting: int = 0
    book_answer: str | None = None
    grade_choices: tuple[str, ...] | None = None
    grade_label: str = ""
    sample_choices: tuple[tuple[str, str], ...] | None = None
    options: tuple[str, ...] | None = None
    picked: int | None = None


def result_markdown(shown: dict) -> str:
    """Write the grade as Markdown, or the message that replaces it.

    Args:
        shown: What the ``show`` or ``nothing_to_ask`` node packed, from the
            "next" pause's note.

    Returns:
        For a grade: the verdict in bold (with "reused" when the same answer
        was graded before), your grade and the flag if there are any, then
        each non-empty list as bullets: Missing, Wrong, Extras and Based on
        (the grade's quotes). For multiple choice, the options with why each
        is wrong take the place of Wrong. Otherwise the message, plus your grade and the
        flag after "I couldn't find support for this grade".
    """
    if shown["kind"] != "graded":
        # nothing_to_ask has no feedback keys; no_support has them.
        return "\n".join([shown["message"], *feedback_lines(shown)])
    reused = " (reused: you gave this answer before)" if shown["reused"] else ""
    lines = [f"**Verdict: {shown['verdict']}**{reused}", *feedback_lines(shown)]
    options = shown.get("options")
    if options:
        lines.append("\nOptions:")
        lines.extend(option_line(option) for option in options)
    # Each list shows only when it has something in it. In Markdown, a line
    # starting with "- " is a bullet.
    for label, key in (
        ("Missing", "missing"),
        ("Wrong", "wrong"),
        ("Extras (no penalty)", "extras"),
        ("Based on", "quotes"),
    ):
        # The options list already says why your pick is wrong.
        if shown[key] and not (options and key == "wrong"):
            lines.append(f"\n{label}:")
            lines.extend(f"- {item}" for item in shown[key])
    return "\n".join(lines)


def option_line(option: dict) -> str:
    """Write one multiple-choice option as a Markdown bullet, now that it's been answered.

    Args:
        option: ``{"text", "why_wrong", "picked"}``, as ``pack_shown()``
            packs it; ``why_wrong`` is ``None`` for the right one.

    Returns:
        e.g. "- ❌ They need no data *(your pick)*: they still learn from data."
    """
    is_right = option["why_wrong"] is None
    mine = " *(your pick)*" if option["picked"] else ""
    if is_right:
        return f"- ✅ **{option['text']}**{mine}"
    return f"- ❌ {option['text']}{mine}: {option['why_wrong']}"


def feedback_lines(shown: dict) -> list[str]:
    """Write your grade and the question's flag as Markdown lines (M3: your feedback).

    Args:
        shown: What the ``show`` or ``save_feedback`` node packed. A
            ``nothing_to_ask`` one has no feedback keys, so ``.get()`` reads them.

    Returns:
        Up to two lines, each starting with a blank line so Markdown keeps
        them as separate paragraphs; none when there's no feedback.
    """
    lines = []
    if shown.get("your_verdict"):
        lines.append(
            f"\n**Your grade: {shown['your_verdict']}** (it counts instead of the tutor's)"
        )
    if shown.get("flag"):
        flag = shown["flag"]
        note = f": {flag['note']}" if flag["note"] else ""
        lines.append(f"\n*Flagged: {flag['reason']}{note}. It won't be asked again.*")
    return lines


def book_answer_markdown(book_answer: dict) -> str:
    """Write an Ask the book answer as Markdown, with its citations, or the message instead.

    Args:
        book_answer: What the study loop's ``ask_book`` node packed (see
            ``shown_answer()`` in ``tutor/graph/agent.py``), from the "next"
            pause's note.

    Returns:
        Your question in bold, then the answer and a "From the book" list:
        each cited section and page, with its quote. Or the message, when
        there's no answer to show.
    """
    lines = [f"**You asked:** {book_answer['question']}", ""]
    if book_answer["kind"] != "answered":
        lines.append(book_answer["message"])
        return "\n".join(lines)
    lines.append(book_answer["answer"])
    lines.append("\nFrom the book:")
    # In Markdown, a line starting with "- " is a bullet; *...* is italics.
    for citation in book_answer["citations"]:
        lines.append(f'- {citation["section"]}, page {citation["pages"]}: *"{citation["quote"]}"*')
    return "\n".join(lines)


def start_screen(db_path: Path, status: str = "") -> Screen:
    """Make the start screen, with fresh numbers on New passage and Review.

    The page shows it when it opens, after Stop, and when a session can't go
    on (the free limit, or a server restart).

    Args:
        db_path: The tutor's database file.
        status: The line at the top, e.g. "Session ended.", or "" for none.

    Returns:
        A screen with no session, only the choice of what to study.
    """
    counts = read_counts(db_path)
    return Screen(None, status=status, new_left=counts["new"], waiting=counts["reviews"])


def screen_after(session_id: str, note: dict, question: str = "", answer: str = "") -> Screen:
    """Turn a pause note into the screen: the question to answer, or what the turn shows.

    Args:
        session_id: The session the note belongs to.
        note: What the pausing node handed to ``interrupt()``: ``{"pause":
            "answer", "label": ..., "question": ...}`` (plus ``"options"``
            for multiple choice) or ``{"pause": "next", "label": ...,
            "shown": ..., "counts": ...}``.
        question: After Submit, the question you answered, so it stays on
            screen above its grade. "" when the turn had no question (there
            was nothing to ask).
        answer: After Submit, your answer, shown locked under the question.

    Returns:
        The screen to render.
    """
    if note["pause"] == "answer":
        # Pause 1: only the question, with an empty, open answer box or the options.
        options = note.get("options")
        return Screen(
            session_id,
            label=note["label"],
            question=note["question"],
            answering=True,
            choosing=False,
            options=tuple(options) if options else None,
        )
    # Pause 2: the grade (or the message), the passage if there is one, the
    # last Ask the book answer if there is one, and the choice of what's next.
    # "nothing_to_ask" has no passage.
    shown = note["shown"]
    passage = shown.get("passage")
    book_answer = note.get("book_answer")
    # Feedback only after a grade: nothing_to_ask has no attempt or question.
    has_grade = shown["kind"] in ("graded", "no_support")
    # The sample's ask (M3 concept "Measuring the grader"): only ever on a
    # "graded" turn, so shown["verdict"] is there to label the choices.
    asking = has_grade and shown["ask_agreement"]
    # After a multiple-choice turn, the note holds the options and your pick.
    # enumerate() numbers them from 0; next() takes the picked one's number.
    options = shown.get("options")
    picked = next((i for i, o in enumerate(options) if o["picked"]), None) if options else None
    return Screen(
        session_id,
        label=note["label"],
        question=question or None,
        answer=answer,
        result=result_markdown(shown),
        passage_label=f"The passage: {passage['section']}, page {passage['pages']}"
        if passage
        else "",
        passage=passage["text"] if passage else None,
        book_answer=book_answer_markdown(book_answer) if book_answer else None,
        grade_choices=tuple(shown["grade_choices"]) if has_grade else None,
        grade_label=(
            "Grade is wrong? Your grade" if shown["kind"] == "graded" else "Give your grade"
        )
        if has_grade
        else "",
        sample_choices=tuple(sample_choices(shown["verdict"])) if asking else None,
        # While the sample's ask is pending, nothing else is offered.
        choosing=not asking,
        new_left=note["counts"]["new"],
        waiting=note["counts"]["reviews"],
        options=tuple(option["text"] for option in options) if options else None,
        picked=picked,
    )


def report_markdown(report: Report) -> str:
    """Write the grading report as Markdown: the agreement, the grade table and the flags.

    Args:
        report: What ``build_report()`` built.

    Returns:
        The agreement and the grade table (rows: the tutor's verdict;
        columns: yours), or how many sampled grades there are so far; the
        grades you corrected on your own; then the flags, as a share of the
        asked questions and a table by reason.
    """
    lines = ["## Grading report", ""]
    if report.agreement is None or report.grade_table is None:
        # Below MIN_SAMPLED: say how far along the sample is, and roughly how
        # many graded answers it takes to get there (1 in SAMPLE_EVERY is asked).
        more = (MIN_SAMPLED - report.sampled) * SAMPLE_EVERY
        lines.append(
            f"**Agreement:** {report.sampled} of {MIN_SAMPLED} sampled grades so far. "
            f"The agreement and the grade table show from {MIN_SAMPLED} on "
            f"(about {more} more graded answers)."
        )
    else:
        agreed = sum(report.grade_table[verdict][verdict] for verdict in report.grade_table)
        # ":.0%" formats 0.8 as "80%": a percentage with no decimals.
        lines.append(
            f"**Agreement: {report.agreement:.0%}** ({agreed} of {report.sampled} sampled grades)"
        )
        lines += ["", "Rows: the tutor's grade. Columns: yours.", ""]
        # A Markdown table: a header row, a row of dashes, then one row each.
        verdicts = list(report.grade_table)
        lines.append("| Tutor ↓ / You → | " + " | ".join(verdicts) + " |")
        lines.append("|---" * (len(verdicts) + 1) + "|")
        for tutor_verdict, row in report.grade_table.items():
            cells = " | ".join(str(row[verdict]) for verdict in verdicts)
            lines.append(f"| **{tutor_verdict}** | {cells} |")
    lines += ["", f"Grades you corrected outside the sample: {report.own_corrections}", ""]
    share = report.flagged_share
    share_text = f" ({share:.0%})" if share is not None else ""
    lines.append(
        f"**Flags:** {report.questions_flagged} of {report.questions_asked} "
        f"asked questions{share_text}"
    )
    lines += ["", "| Reason | Questions |", "|---|---|"]
    lines += [f"| {label} | {count} |" for label, count in report.flags_by_reason.items()]
    return "\n".join(lines)


def on_study(
    graph: CompiledStateGraph,
    db_path: Path,
    session_id: str | None,
    topic: str | None,
    button: str | None,
    answer_type: str = "typed",
) -> Screen:
    """Study this topic, New passage or Review: start a session, or go on to its next turn.

    Args:
        graph: The compiled study graph.
        db_path: The tutor's database file.
        session_id: The tab's session, or ``None`` on the start screen.
        topic: The typed topic, or ``None`` when a button was pressed.
        button: ``"new"`` (New passage) or ``"review"`` (Review), or ``None``
            for a typed topic.
        answer_type: "typed", "mc" or "mixed". Only a new session reads it:
            it's chosen once per session.

    Returns:
        The question to answer, or a message saying why there's nothing to
        ask, with the choice again. The start screen with a message if the free limit is
        reached or the session was lost.
    """
    try:
        if session_id is None:
            session_id, note = start_session(graph, db_path, topic, button, answer_type)
        else:
            # The reply wait_for_next expects at the "next" pause.
            reply = {"stop": False, "topic": topic, "button": button}
            note = resume_session(graph, db_path, session_id, reply)
    except FreeLimitReached:
        # The turn stopped halfway, so the session ends here, as in the
        # terminal. A question that wasn't graded stays unused and comes back.
        return start_screen(db_path, FREE_LIMIT)
    except SessionLost:
        return start_screen(db_path, SESSION_LOST)
    return screen_after(session_id, note)


def on_submit(
    graph: CompiledStateGraph, db_path: Path, session_id: str, question: str, answer: str | int
) -> Screen:
    """Submit: resume the paused session with your answer, and show its grade.

    The caller has already refused an empty answer, so ``grade_answer()``
    never gets one.

    Args:
        graph: The compiled study graph.
        db_path: The tutor's database file.
        session_id: The tab's session, paused at the "answer" pause.
        question: The question on screen, kept above the grade.
        answer: Your answer, as typed, or the position of your pick.

    Returns:
        The grade, the passage and the choice of what's next. The start screen
        with a message if the free limit is reached or the session was lost.
    """
    try:
        note = resume_session(graph, db_path, session_id, answer)
    except FreeLimitReached:
        return start_screen(db_path, FREE_LIMIT)
    except SessionLost:
        return start_screen(db_path, SESSION_LOST)
    # A pick isn't text for the answer box: screen_after() reads it from the note.
    return screen_after(session_id, note, question, answer if isinstance(answer, str) else "")


def on_ask(
    graph: CompiledStateGraph,
    db_path: Path,
    session_id: str,
    question: str,
    answer: str,
    book_question: str,
) -> Screen:
    """Ask: send your question to the paused session, and show the book's answer.

    The caller has already refused an empty question.

    Args:
        graph: The compiled study graph.
        db_path: The tutor's database file.
        session_id: The tab's session, paused at the "next" pause.
        question: The study question on screen, kept above its grade.
        answer: Your answer to it, kept under the question.
        book_question: What you typed in the Ask the book box.

    Returns:
        The same turn's screen, with the cited answer (or a message) added.
        The start screen with a message if the free limit is reached or the
        session was lost.
    """
    try:
        # The reply wait_for_next expects, with the question under "ask". The
        # topic is ignored on this path: the next turn's reply sets it again.
        reply = {"stop": False, "topic": None, "ask": book_question}
        note = resume_session(graph, db_path, session_id, reply)
    except FreeLimitReached:
        return start_screen(db_path, FREE_LIMIT)
    except SessionLost:
        return start_screen(db_path, SESSION_LOST)
    return screen_after(session_id, note, question, answer)


def on_feedback(
    graph: CompiledStateGraph,
    db_path: Path,
    session_id: str,
    question: str,
    answer: str,
    feedback: dict,
) -> Screen:
    """Save my grade / Flag: send your feedback to the paused session, and show what was saved.

    Args:
        graph: The compiled study graph.
        db_path: The tutor's database file.
        session_id: The tab's session, paused at the "next" pause after a grade.
        question: The study question on screen, kept above its grade.
        answer: Your answer to it, kept under the question.
        feedback: ``{"grade": "partly correct"}`` or ``{"flag": {"reason":
            "ambiguous", "note": ...}}``.

    Returns:
        The same turn's screen, with your grade or the flag in the grade box.
        The start screen with a message if the session was lost.
    """
    try:
        # The reply wait_for_next expects, with the feedback's key added. The
        # topic is ignored on this path, as for Ask.
        note = resume_session(
            graph, db_path, session_id, {"stop": False, "topic": None, **feedback}
        )
    except SessionLost:
        return start_screen(db_path, SESSION_LOST)
    return screen_after(session_id, note, question, answer)


def on_stop(graph: CompiledStateGraph, db_path: Path, session_id: str) -> Screen:
    """Stop: end the session, and go back to the start screen.

    Args:
        graph: The compiled study graph.
        db_path: The tutor's database file.
        session_id: The tab's session, paused at the "next" pause.

    Returns:
        The start screen, saying the session ended.
    """
    try:
        resume_session(graph, db_path, session_id, {"stop": True, "topic": None})
    except SessionLost:
        # The session is already gone (a restart): stopping it changes
        # nothing, and the start screen is right either way.
        pass
    return start_screen(db_path, SESSION_ENDED)


def on_report(db_path: Path) -> str:
    """Opening the Grading report tab: build the report from the database, as Markdown.

    It opens its own connection, like every click (see "A connection per
    call" in ``session.py``), and reads only, so it never touches a paused
    session.

    Args:
        db_path: The tutor's database file.

    Returns:
        The report, written by ``report_markdown()``.
    """
    conn = connect(db_path)
    try:
        return report_markdown(build_report(conn))
    finally:
        # finally runs whether build_report() returned or raised, so the
        # connection is always closed.
        conn.close()


def build_page(graph: CompiledStateGraph, db_path: Path) -> gr.Blocks:
    """Build the study page: lay out its boxes, and connect each button to its handler.

    Args:
        graph: The compiled study graph, built once for the whole server, so
            every click finds the paused sessions in the same checkpointer.
        db_path: The tutor's database file.

    Returns:
        The page, ready to mount in the FastAPI app (``main.py``).
    """
    # gr.Blocks builds a page from the components created inside the "with"
    # block, top to bottom. analytics_enabled=False stops Gradio from sending
    # usage statistics to its makers.
    with gr.Blocks(title="Study Tutor", analytics_enabled=False) as page:
        # gr.State holds a value for this browser tab only, kept on the server:
        # here the session id. Two tabs are two separate sessions.
        session_state = gr.State(None)
        # True while the question on screen is multiple choice, so Submit
        # knows whether to read the answer box or the options.
        is_mc_state = gr.State(False)
        gr.Markdown("# Study Tutor")
        # Two tabs: "Study", and "Grading report" (M3 concept "Measuring the
        # grader"). Each component created inside a "with gr.Tab(...)" block
        # belongs to that tab, and the page shows one tab at a time. The
        # boxes keep working while their tab is hidden.
        with gr.Tab("Study"):
            status_text = gr.Markdown(visible=False)

            # The question, the answer box and Submit. visible=False hides a part
            # until render() shows it.
            with gr.Column(visible=False) as question_area:
                gr.Markdown("### Question")
                # "New passage" or "Review" (M4 concept "New and Review").
                label_text = gr.Markdown()
                question_text = gr.Markdown()
                answer_box = gr.Textbox(label="Your answer", lines=4)
                # Multiple choice: the 4 options, filled in by render().
                option_radio = gr.Radio(label="Pick one", choices=[], visible=False)
                submit_button = gr.Button("Submit", variant="primary")

            # The grade (or the message shown instead of one).
            result_text = gr.Markdown(visible=False)

            # The passage, in a read-only text box: it shows the text exactly as
            # stored, where Markdown would turn a stray "*" or "_" into formatting.
            with gr.Column(visible=False) as passage_area:
                passage_box = gr.Textbox(label="The passage", lines=10, interactive=False)
                gr.Markdown(CREDIT)

            # "Is this grade right?" (M3 concept "Measuring the grader"): shown
            # on a grade in the fixed sample, under the passage, so you can
            # read the passage before you answer. The radio's choices are
            # (label, verdict) pairs, filled in by render().
            with gr.Column(visible=False) as sample_area:
                gr.Markdown(SAMPLE_PROMPT)
                sample_radio = gr.Radio(label="The grade you'd give", choices=[])
                sample_button = gr.Button("Send my answer", variant="primary")

            # Your feedback (M3): your grade, and a flag with its reason and note.
            # A gr.Accordion is a section that opens and closes on a click; it
            # starts closed, so it stays out of the way until you need it. A
            # gr.Radio is a list of round buttons, one choice at a time. Its
            # choices can be (label, value) pairs: you see the label, and the
            # handler receives the value (here the flag reason's saved id).
            with gr.Accordion("Your feedback", open=False, visible=False) as feedback_area:
                grade_radio = gr.Radio(label="Grade is wrong? Your grade", choices=[])
                grade_button = gr.Button("Save my grade")
                flag_radio = gr.Radio(
                    label="Flag this question",
                    choices=[(label, reason) for reason, label in FLAG_REASONS.items()],
                )
                flag_note = gr.Textbox(label="Note (optional)")
                flag_button = gr.Button("Flag")

            # Ask the book: the answer to your last question, and the box to ask
            # one. Shown only during a session, at the pause after a turn.
            book_answer_text = gr.Markdown(visible=False)
            with gr.Column(visible=False) as ask_area:
                book_question_box = gr.Textbox(
                    label="Ask the book",
                    placeholder="e.g. How is tagging different from classification?",
                )
                ask_button = gr.Button("Ask")

            # What to study: the same choice at the start and after every turn.
            with gr.Column() as choice_area:
                choice_prompt = gr.Markdown(START_PROMPT)
                # Chosen once per session, so it's hidden while one runs. The
                # box keeps your choice for the next session.
                answer_type_radio = gr.Radio(
                    label="Questions",
                    choices=[(label, answer_type) for answer_type, label in ANSWER_TYPES.items()],
                    value="typed",
                )
                topic_box = gr.Textbox(label="Topic", placeholder="e.g. gradient descent")
                with gr.Row():
                    study_button = gr.Button("Study this topic", variant="primary")
                    # render() adds the number behind each: "Review (10 waiting)".
                    new_button = gr.Button("New passage")
                    review_button = gr.Button("Review")
                    stop_button = gr.Button("Stop", visible=False)

        # The grading report: one Markdown box, filled each time the tab is
        # opened (report_tab.select below), so it always reflects what's saved.
        with gr.Tab("Grading report") as report_tab:
            report_text = gr.Markdown("Open this tab to see the report.")

        # Every box a click can change. A handler returns a dict keyed by these
        # components, and Gradio updates only the boxes in that dict.
        everything = [
            session_state,
            is_mc_state,
            status_text,
            question_area,
            label_text,
            question_text,
            answer_box,
            option_radio,
            submit_button,
            result_text,
            passage_area,
            passage_box,
            sample_area,
            sample_radio,
            feedback_area,
            grade_radio,
            grade_button,
            flag_radio,
            flag_note,
            book_answer_text,
            ask_area,
            book_question_box,
            ask_button,
            choice_area,
            choice_prompt,
            answer_type_radio,
            topic_box,
            new_button,
            review_button,
            stop_button,
        ]

        def render(screen: Screen) -> dict:
            """Turn a Screen into every box's new value and visibility.

            ``gr.update(...)`` names the properties of a box to change, such
            as ``value``, ``visible`` or ``interactive`` (whether you can type
            in it or click it); a plain value only sets the box's value.
            """
            in_session = screen.session_id is not None
            is_mc = screen.options is not None
            return {
                session_state: screen.session_id,
                is_mc_state: is_mc,
                status_text: gr.update(value=screen.status, visible=bool(screen.status)),
                question_area: gr.update(visible=screen.question is not None),
                # In Markdown, *...* is italics.
                label_text: f"*{screen.label}*" if screen.label else "",
                question_text: screen.question or "",
                answer_box: gr.update(
                    value=screen.answer, interactive=screen.answering, visible=not is_mc
                ),
                # (text, position) pairs: you see the text, Submit gets the position.
                option_radio: gr.update(
                    choices=[(text, i) for i, text in enumerate(screen.options or ())],
                    value=screen.picked,
                    interactive=screen.answering,
                    visible=is_mc,
                ),
                submit_button: gr.update(
                    visible=screen.answering, interactive=True, value="Submit"
                ),
                result_text: gr.update(
                    value=screen.result or "", visible=screen.result is not None
                ),
                passage_area: gr.update(visible=screen.passage is not None),
                passage_box: gr.update(value=screen.passage or "", label=screen.passage_label),
                sample_area: gr.update(visible=screen.sample_choices is not None),
                # list(...) turns the tuple of pairs into the list Gradio expects;
                # value=None so no answer is picked in advance.
                sample_radio: gr.update(choices=list(screen.sample_choices or ()), value=None),
                feedback_area: gr.update(
                    visible=screen.grade_choices is not None and screen.choosing
                ),
                # value=None clears the last pick, so a saved choice isn't
                # sent again by accident.
                grade_radio: gr.update(
                    choices=list(screen.grade_choices or ()),
                    value=None,
                    label=screen.grade_label,
                    # Empty after a multiple-choice grade: only the flag is offered.
                    visible=bool(screen.grade_choices),
                ),
                grade_button: gr.update(visible=bool(screen.grade_choices)),
                flag_radio: gr.update(value=None),
                flag_note: "",
                book_answer_text: gr.update(
                    value=screen.book_answer or "", visible=screen.book_answer is not None
                ),
                ask_area: gr.update(visible=in_session and screen.choosing),
                book_question_box: gr.update(value="", interactive=True),
                ask_button: gr.update(interactive=True, value="Ask"),
                choice_area: gr.update(visible=screen.choosing),
                choice_prompt: NEXT_PROMPT if in_session else START_PROMPT,
                answer_type_radio: gr.update(visible=not in_session),
                topic_box: "",
                # A button's value is the text on it. Both stay clickable at
                # 0: Review then says when the next one is due.
                new_button: gr.update(value=f"New passage ({screen.new_left} left)"),
                review_button: gr.update(value=f"Review ({screen.waiting} waiting)"),
                stop_button: gr.update(visible=in_session),
            }

        def study_topic(session_id: str | None, topic: str, answer_type: str) -> dict:
            """Study this topic (or Enter in the box): refuse an empty topic, else study it."""
            if not topic.strip():
                # gr.Warning shows a small notice on the page. A gr.update()
                # with nothing in it changes nothing. (Gradio refuses an empty
                # dict: it needs at least one box to "update".)
                gr.Warning("Type a topic first, or press New passage or Review.")
                return {topic_box: gr.update()}
            return render(on_study(graph, db_path, session_id, topic.strip(), None, answer_type))

        def study_new(session_id: str | None, answer_type: str) -> dict:
            """New passage: the next one in book order that you haven't studied."""
            return render(on_study(graph, db_path, session_id, None, "new", answer_type))

        def study_review(session_id: str | None, answer_type: str) -> dict:
            """Review: the passage that has been due the longest."""
            return render(on_study(graph, db_path, session_id, None, "review", answer_type))

        def open_page() -> dict:
            """Opening or refreshing the page: the start screen, with the buttons' numbers."""
            return render(start_screen(db_path))

        def lock_submit() -> dict:
            """Grey out the answer and Submit the moment Submit is clicked."""
            return {
                answer_box: gr.update(interactive=False),
                option_radio: gr.update(interactive=False),
                submit_button: gr.update(interactive=False, value="Grading…"),
            }

        def submit_answer(
            session_id: str, question: str, answer: str, is_mc: bool, pick: int | None
        ) -> dict:
            """Submit: refuse an empty answer or no pick, else grade it."""
            if is_mc:
                # "is None", because 0 is a real pick: the first option.
                if pick is None:
                    gr.Warning("Pick an option first.")
                    return {
                        option_radio: gr.update(interactive=True),
                        submit_button: gr.update(interactive=True, value="Submit"),
                    }
                return render(on_submit(graph, db_path, session_id, question, pick))
            if not answer.strip():
                gr.Warning("Please type an answer first.")
                # Undo lock_submit, so you can type it.
                return {
                    answer_box: gr.update(interactive=True),
                    submit_button: gr.update(interactive=True, value="Submit"),
                }
            return render(on_submit(graph, db_path, session_id, question, answer))

        def lock_ask() -> dict:
            """Grey out the question box and Ask the moment Ask is clicked."""
            return {
                book_question_box: gr.update(interactive=False),
                ask_button: gr.update(interactive=False, value="Searching the book…"),
            }

        def ask_book(session_id: str, question: str, answer: str, book_question: str) -> dict:
            """Ask: refuse an empty question, else ask the book."""
            if not book_question.strip():
                gr.Warning("Type a question for the book first.")
                # Undo lock_ask, so you can type it.
                return {
                    book_question_box: gr.update(interactive=True),
                    ask_button: gr.update(interactive=True, value="Ask"),
                }
            return render(
                on_ask(graph, db_path, session_id, question, answer, book_question.strip())
            )

        def save_grade(session_id: str, question: str, answer: str, grade: str | None) -> dict:
            """Save my grade: refuse when no grade is picked, else save it."""
            if grade is None:
                gr.Warning("Pick your grade first.")
                return {grade_radio: gr.update()}
            return render(
                on_feedback(graph, db_path, session_id, question, answer, {"grade": grade})
            )

        def send_sample(session_id: str, question: str, answer: str, verdict: str | None) -> dict:
            """Send my answer: refuse when nothing is picked, else save it.

            It travels like "Save my grade": the study loop knows the grade
            is in the sample, and saves it as a sampled mark.
            """
            if verdict is None:
                gr.Warning("Pick the grade you'd give first.")
                return {sample_radio: gr.update()}
            return render(
                on_feedback(graph, db_path, session_id, question, answer, {"grade": verdict})
            )

        def show_report() -> str:
            """Opening the Grading report tab: build the report afresh."""
            return on_report(db_path)

        def flag(
            session_id: str, question: str, answer: str, reason: str | None, note: str
        ) -> dict:
            """Flag: refuse when no reason is picked, else save the flag."""
            if reason is None:
                gr.Warning("Pick a reason for the flag first.")
                return {flag_radio: gr.update()}
            feedback = {"flag": {"reason": reason, "note": note}}
            return render(on_feedback(graph, db_path, session_id, question, answer, feedback))

        def stop(session_id: str) -> dict:
            """Stop: end the session."""
            return render(on_stop(graph, db_path, session_id))

        # The wiring: which function each click calls, with which boxes'
        # values (inputs, in the function's argument order), and which boxes
        # its return value may change (outputs).
        # .load fires each time a browser opens or refreshes the page. The page
        # itself is built once, when the server starts, so numbers written
        # into the buttons there would soon be out of date.
        page.load(open_page, outputs=everything)
        study_inputs = [session_state, topic_box, answer_type_radio]
        study_button.click(study_topic, inputs=study_inputs, outputs=everything)
        topic_box.submit(study_topic, inputs=study_inputs, outputs=everything)
        button_inputs = [session_state, answer_type_radio]
        new_button.click(study_new, inputs=button_inputs, outputs=everything)
        review_button.click(study_review, inputs=button_inputs, outputs=everything)
        stop_button.click(stop, inputs=session_state, outputs=everything)
        # Two steps, one after the other: lock_submit runs at once
        # (queue=False skips Gradio's queue of waiting clicks), so the button is
        # grey before grading starts; .then() runs submit_answer after it.
        submit_button.click(
            lock_submit, outputs=[answer_box, option_radio, submit_button], queue=False
        ).then(
            submit_answer,
            inputs=[session_state, question_text, answer_box, is_mc_state, option_radio],
            outputs=everything,
        )
        grade_button.click(
            save_grade,
            inputs=[session_state, question_text, answer_box, grade_radio],
            outputs=everything,
        )
        flag_button.click(
            flag,
            inputs=[session_state, question_text, answer_box, flag_radio, flag_note],
            outputs=everything,
        )
        sample_button.click(
            send_sample,
            inputs=[session_state, question_text, answer_box, sample_radio],
            outputs=everything,
        )
        # .select fires when the tab is clicked open.
        report_tab.select(show_report, outputs=report_text)
        # The same two steps for Ask: grey it out at once, then ask the book.
        ask_button.click(lock_ask, outputs=[book_question_box, ask_button], queue=False).then(
            ask_book,
            inputs=[session_state, question_text, answer_box, book_question_box],
            outputs=everything,
        )
    return page
