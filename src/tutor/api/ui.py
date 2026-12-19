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
"""

from dataclasses import dataclass
from pathlib import Path

import gradio as gr
from langgraph.graph.state import CompiledStateGraph

from tutor.api.session import SessionLost, resume_session, start_session
from tutor.feedback import FLAG_REASONS
from tutor.llm import FreeLimitReached

CREDIT = (
    "From [*Dive into Deep Learning*](https://d2l.ai) by Aston Zhang, Zachary C. Lipton, "
    "Mu Li and Alexander J. Smola, licensed under "
    "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)."
)
"""The book's credit, shown under every passage (PLAN.md › Citations)."""

START_PROMPT = "**What do you want to study?** Type a topic, or let the tutor choose."
NEXT_PROMPT = "**Next:** type a topic, let the tutor choose, or stop."

SESSION_ENDED = "Session ended. Type a topic or press You choose to start a new one."
FREE_LIMIT = "Free limit reached: Groq's free tier is used up for now. Try again later."
SESSION_LOST = (
    "This session was lost when the server restarted. "
    "Type a topic or press You choose to start a new one."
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
        choosing: True to show the topic box and the Study this topic / You
            choose buttons (plus Stop, during a session). During a session it
            also shows the Ask the book box.
        book_answer: Markdown for the last Ask the book question: the cited
            answer, or the message shown instead. ``None`` hides it.
        grade_choices: The verdicts the grade picker offers, or ``None`` to
            hide the feedback section (no grade on this turn). A tuple, not
            a list, so the frozen Screen stays a fixed value.
        grade_label: The grade picker's title: "Grade is wrong? Your
            grade" after a grade, "Give your grade" when it wasn't supported.
    """

    session_id: str | None
    status: str = ""
    question: str | None = None
    answer: str = ""
    answering: bool = False
    result: str | None = None
    passage_label: str = ""
    passage: str | None = None
    choosing: bool = True
    book_answer: str | None = None
    grade_choices: tuple[str, ...] | None = None
    grade_label: str = ""


def result_markdown(shown: dict) -> str:
    """Write the grade as Markdown, or the message that replaces it.

    Args:
        shown: What the ``show`` or ``not_covered`` node packed, from the
            "next" pause's note.

    Returns:
        For a grade: the verdict in bold (with "reused" when the same answer
        was graded before), your grade and the flag if there are any, then
        each non-empty list as bullets: Missing, Wrong, Extras and Based on
        (the grade's quotes). Otherwise the message, plus your grade and the
        flag after "I couldn't find support for this grade".
    """
    if shown["kind"] != "graded":
        # not_covered has no feedback keys; no_support has them.
        return "\n".join([shown["message"], *feedback_lines(shown)])
    reused = " (reused: you gave this answer before)" if shown["reused"] else ""
    lines = [f"**Verdict: {shown['verdict']}**{reused}", *feedback_lines(shown)]
    # Each list shows only when it has something in it. In Markdown, a line
    # starting with "- " is a bullet.
    for label, key in (
        ("Missing", "missing"),
        ("Wrong", "wrong"),
        ("Extras (no penalty)", "extras"),
        ("Based on", "quotes"),
    ):
        if shown[key]:
            lines.append(f"\n{label}:")
            lines.extend(f"- {item}" for item in shown[key])
    return "\n".join(lines)


def feedback_lines(shown: dict) -> list[str]:
    """Write your grade and the question's flag as Markdown lines (M3: your feedback).

    Args:
        shown: What the ``show`` or ``save_feedback`` node packed. A
            ``not_covered`` one has no feedback keys, so ``.get()`` reads them.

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


def screen_after(session_id: str, note: dict, question: str = "", answer: str = "") -> Screen:
    """Turn a pause note into the screen: the question to answer, or what the turn shows.

    Args:
        session_id: The session the note belongs to.
        note: What the pausing node handed to ``interrupt()``: ``{"pause":
            "answer", "question": ...}`` or ``{"pause": "next", "shown": ...}``.
        question: After Submit, the question you answered, so it stays on
            screen above its grade. "" when the turn had no question (a topic
            the material doesn't cover).
        answer: After Submit, your answer, shown locked under the question.

    Returns:
        The screen to render.
    """
    if note["pause"] == "answer":
        # Pause 1: only the question and an empty, open answer box.
        return Screen(session_id, question=note["question"], answering=True, choosing=False)
    # Pause 2: the grade (or the message), the passage if there is one, the
    # last Ask the book answer if there is one, and the choice of what's next.
    # "not_covered" has no passage.
    shown = note["shown"]
    passage = shown.get("passage")
    book_answer = note.get("book_answer")
    # Feedback only after a grade: not_covered has no attempt or question.
    has_grade = shown["kind"] in ("graded", "no_support")
    return Screen(
        session_id,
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
    )


def on_study(
    graph: CompiledStateGraph, db_path: Path, session_id: str | None, topic: str | None
) -> Screen:
    """Study this topic / You choose: start a session, or go on to the next turn of this one.

    Args:
        graph: The compiled study graph.
        db_path: The tutor's database file.
        session_id: The tab's session, or ``None`` on the start screen.
        topic: The typed topic, or ``None`` for "You choose".

    Returns:
        The question to answer, or the "doesn't cover this" message with the
        choice again. The start screen with a message if the free limit is
        reached or the session was lost.
    """
    try:
        if session_id is None:
            session_id, note = start_session(graph, db_path, topic)
        else:
            # The reply wait_for_next expects at the "next" pause.
            note = resume_session(graph, db_path, session_id, {"stop": False, "topic": topic})
    except FreeLimitReached:
        # The turn stopped halfway, so the session ends here, as in the
        # terminal. A question that wasn't graded stays unused and comes back.
        return Screen(None, status=FREE_LIMIT)
    except SessionLost:
        return Screen(None, status=SESSION_LOST)
    return screen_after(session_id, note)


def on_submit(
    graph: CompiledStateGraph, db_path: Path, session_id: str, question: str, answer: str
) -> Screen:
    """Submit: resume the paused session with your answer, and show its grade.

    The caller has already refused an empty answer, so ``grade_answer()``
    never gets one.

    Args:
        graph: The compiled study graph.
        db_path: The tutor's database file.
        session_id: The tab's session, paused at the "answer" pause.
        question: The question on screen, kept above the grade.
        answer: Your answer, as typed.

    Returns:
        The grade, the passage and the choice of what's next. The start screen
        with a message if the free limit is reached or the session was lost.
    """
    try:
        note = resume_session(graph, db_path, session_id, answer)
    except FreeLimitReached:
        return Screen(None, status=FREE_LIMIT)
    except SessionLost:
        return Screen(None, status=SESSION_LOST)
    return screen_after(session_id, note, question, answer)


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
        return Screen(None, status=FREE_LIMIT)
    except SessionLost:
        return Screen(None, status=SESSION_LOST)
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
        return Screen(None, status=SESSION_LOST)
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
    return Screen(None, status=SESSION_ENDED)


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
        gr.Markdown("# Study Tutor")
        status_text = gr.Markdown(visible=False)

        # The question, the answer box and Submit. visible=False hides a part
        # until render() shows it.
        with gr.Column(visible=False) as question_area:
            gr.Markdown("### Question")
            question_text = gr.Markdown()
            answer_box = gr.Textbox(label="Your answer", lines=4)
            submit_button = gr.Button("Submit", variant="primary")

        # The grade (or the message shown instead of one).
        result_text = gr.Markdown(visible=False)

        # The passage, in a read-only text box: it shows the text exactly as
        # stored, where Markdown would turn a stray "*" or "_" into formatting.
        with gr.Column(visible=False) as passage_area:
            passage_box = gr.Textbox(label="The passage", lines=10, interactive=False)
            gr.Markdown(CREDIT)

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
            topic_box = gr.Textbox(label="Topic", placeholder="e.g. gradient descent")
            with gr.Row():
                study_button = gr.Button("Study this topic", variant="primary")
                you_choose_button = gr.Button("You choose")
                stop_button = gr.Button("Stop", visible=False)

        # Every box a click can change. A handler returns a dict keyed by these
        # components, and Gradio updates only the boxes in that dict.
        everything = [
            session_state,
            status_text,
            question_area,
            question_text,
            answer_box,
            submit_button,
            result_text,
            passage_area,
            passage_box,
            feedback_area,
            grade_radio,
            flag_radio,
            flag_note,
            book_answer_text,
            ask_area,
            book_question_box,
            ask_button,
            choice_area,
            choice_prompt,
            topic_box,
            stop_button,
        ]

        def render(screen: Screen) -> dict:
            """Turn a Screen into every box's new value and visibility.

            ``gr.update(...)`` names the properties of a box to change, such
            as ``value``, ``visible`` or ``interactive`` (whether you can type
            in it or click it); a plain value only sets the box's value.
            """
            in_session = screen.session_id is not None
            return {
                session_state: screen.session_id,
                status_text: gr.update(value=screen.status, visible=bool(screen.status)),
                question_area: gr.update(visible=screen.question is not None),
                question_text: screen.question or "",
                answer_box: gr.update(value=screen.answer, interactive=screen.answering),
                submit_button: gr.update(
                    visible=screen.answering, interactive=True, value="Submit"
                ),
                result_text: gr.update(
                    value=screen.result or "", visible=screen.result is not None
                ),
                passage_area: gr.update(visible=screen.passage is not None),
                passage_box: gr.update(value=screen.passage or "", label=screen.passage_label),
                feedback_area: gr.update(
                    visible=screen.grade_choices is not None and screen.choosing
                ),
                # value=None clears the last pick, so a saved choice isn't
                # sent again by accident.
                grade_radio: gr.update(
                    choices=list(screen.grade_choices or ()),
                    value=None,
                    label=screen.grade_label,
                ),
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
                topic_box: "",
                stop_button: gr.update(visible=in_session),
            }

        def study_topic(session_id: str | None, topic: str) -> dict:
            """Study this topic (or Enter in the box): refuse an empty topic, else study it."""
            if not topic.strip():
                # gr.Warning shows a small notice on the page. A gr.update()
                # with nothing in it changes nothing. (Gradio refuses an empty
                # dict: it needs at least one box to "update".)
                gr.Warning("Type a topic first, or press You choose.")
                return {topic_box: gr.update()}
            return render(on_study(graph, db_path, session_id, topic.strip()))

        def you_choose(session_id: str | None) -> dict:
            """You choose: the tutor picks the next new passage."""
            return render(on_study(graph, db_path, session_id, None))

        def lock_submit() -> dict:
            """Grey out the answer box and Submit the moment Submit is clicked."""
            return {
                answer_box: gr.update(interactive=False),
                submit_button: gr.update(interactive=False, value="Grading…"),
            }

        def submit_answer(session_id: str, question: str, answer: str) -> dict:
            """Submit: refuse an empty answer, else grade it."""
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
        study_button.click(study_topic, inputs=[session_state, topic_box], outputs=everything)
        topic_box.submit(study_topic, inputs=[session_state, topic_box], outputs=everything)
        you_choose_button.click(you_choose, inputs=session_state, outputs=everything)
        stop_button.click(stop, inputs=session_state, outputs=everything)
        # Two steps, one after the other: lock_submit runs at once
        # (queue=False skips Gradio's queue of waiting clicks), so the button is
        # grey before grading starts; .then() runs submit_answer after it.
        submit_button.click(lock_submit, outputs=[answer_box, submit_button], queue=False).then(
            submit_answer,
            inputs=[session_state, question_text, answer_box],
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
        # The same two steps for Ask: grey it out at once, then ask the book.
        ask_button.click(lock_ask, outputs=[book_question_box, ask_button], queue=False).then(
            ask_book,
            inputs=[session_state, question_text, answer_box, book_question_box],
            outputs=everything,
        )
    return page
