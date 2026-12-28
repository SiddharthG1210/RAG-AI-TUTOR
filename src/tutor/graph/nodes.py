"""The steps of a study turn: each one reads the state, calls a tool, and returns its changes.

M1 concepts "The study loop: state, nodes, edges" and "Conditional edges". A
LangGraph node is a plain function. LangGraph calls it with the current state
(and, because it has a ``runtime`` parameter, the run's ``Runtime``, which
carries our ``Context``), and merges the dict it returns into the state. A
node never calls another node: the edges in ``build.py`` decide what runs
next, and its routing functions choose between edges by reading the state.

The turn, with the keys each node adds:

    {"topic": ...}
       │ catch_up       once per session: schedules answers left over from earlier days (M4)
       │ pick_passage   search() for a typed topic, else next_new_passage()
    + passage_id (None: nothing close enough), write_tries = 0
       │ pick_question  next_unused_question(), writing questions first if the pool is empty
    + question_id (None: no question passed), write_tries + 1 if it wrote
       │ ask            PAUSE 1: hands the question out with interrupt(), takes the answer back in
    + answer
       │ grade          grade_answer(), then mark_question_used()
    + result
       │ show           packs the grade and the passage, ready to show
    + shown
       │ wait_for_next  PAUSE 2: hands out shown; asks for the next topic, "You choose", or stop
    + topic, stop
       │ schedule       FSRS picks the day the passage comes back, from your final grade (M4)
    (not stopping: back to pick_passage for the next turn)

During the pause after a turn you can also ask the book a question (M2
concept "Answers grounded in several passages"):

       │ wait_for_next  your reply carries "ask": "How is tagging different…?"
    + book_question
       │ ask_book       runs Ask the book's agent loop (tutor.graph.agent)
    + book_answer
       │ wait_for_next  PAUSE 2 again: hands out shown and book_answer

During the same pause you can also give your feedback (M3 concept
"Capturing your feedback"):

       │ wait_for_next  your reply carries "grade": "partly correct", or "flag": {...}
    + feedback
       │ save_feedback  saves your grade (marks) or the flag (flags)
    + result (with your verdict), shown (repacked), feedback cleared
       │ wait_for_next  PAUSE 2 again: hands out the repacked shown

On every 4th grade (M3 concept "Measuring the grader"), ``show`` packs
``shown["ask_agreement"] = True``, and the first reply at this pause must be
your answer to "Is this grade right?": it carries ``"grade"`` and takes the
same path through ``save_feedback``, which saves it as a sampled mark.

**Multiple choice** (M3 concept "Multiple-choice questions") takes the same
path. ``pick_passage`` also decides the turn's type (``turn_type``), and three
steps look at it: ``pick_question`` uses that type's pool, ``ask`` hands out
the options too and gets a position back, and ``grade`` compares it in code.

Three more nodes sit on the forks: ``not_covered`` packs "the material doesn't
cover this" as ``shown`` (a typed topic with no passage close enough);
``fall_back_to_typed`` turns a multiple-choice turn into a typed one when the
passage's MC questions failed twice; and ``skip_passage`` saves a passage
whose typed questions failed twice, so it's never picked again. A node that
can come up empty records ``None`` in the state instead of raising, so the
routing function can read what happened.

**Nothing is printed (M1 concept "API and UI").** In the web server, a node
runs inside the server program, so ``print()`` would only reach the server's
console, never the page. What a turn shows is put in the state as ``shown``
instead, and ``wait_for_next`` hands it out in its pause note: whoever runs
the graph (the page, or ``scripts/study.py``) shows it.

**Pausing (M1 concept "Pausing for your answer").** ``interrupt(value)`` stops
the graph and hands ``value`` out to whoever called ``graph.invoke()``; the
state is saved by the checkpointer. The caller resumes with
``graph.invoke(Command(resume=reply), ...)``, and LangGraph runs the paused
node again from its first line: this time ``interrupt()`` returns ``reply``.
So a pausing node does nothing before ``interrupt()`` except harmless reads
(PLAN.md › Pausing for your answer): a save or an LLM call there would happen
twice. What each pause hands out is a dict with a ``"pause"`` key, so the
caller can tell the two pauses apart.
"""

import dataclasses
import logging
import sqlite3

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from tutor.db import (
    count_session_attempts,
    get_attempt,
    get_flag,
    get_mark,
    get_passage,
    get_question,
    mark_question_used,
    next_new_passage,
    next_unused_question,
    passages_asked_in_session,
    save_skip,
    skipped_passage_ids,
)
from tutor.feedback import (
    FLAG_REASONS,
    correct_grade,
    flag_question,
    grade_choices,
    is_sampled,
)
from tutor.grading import GradedAnswer, grade_answer
from tutor.graph.agent import ask_the_book, build_agent_graph, shown_answer
from tutor.graph.state import Context, State
from tutor.llm import UnusableAnswer
from tutor.mc import grade_pick, load_options, type_for_turn, write_mc_questions
from tutor.questions import write_questions
from tutor.retrieval.search import search
from tutor.scheduling import schedule_answer, schedule_missed_answers

MAX_WRITE_TRIES = 2
"""How many times a passage's questions are written before it's skipped
(PLAN.md › Quotes checked in code: write once more, then skip the passage)."""

# Python's logging module: getLogger(__name__) gives this file its own named
# logger ("tutor.graph.nodes"). With nothing configured, logging still prints
# warnings and errors to the console (its "last resort" handler), so a skip
# shows up in the terminal and in the web server's window alike.
logger = logging.getLogger(__name__)


def catch_up(state: State, runtime: Runtime[Context]) -> dict:
    """Schedule the answers from earlier study days that never reached Next or Stop.

    M4 concept "Scheduling with FSRS". It's the first step of every session
    and runs once: later turns start at ``pick_passage``.
    ``schedule_missed_answers()`` does the work.

    Args:
        state: Unused; every node takes it.
        runtime: Gives the database connection and the clock.

    Returns:
        ``{}``: the schedule lives in the database, not the state.
    """
    schedule_missed_answers(runtime.context.conn, runtime.context.clock())
    return {}


def pick_passage(state: State, runtime: Runtime[Context]) -> dict:
    """Pick the turn's passage: the closest one to a typed topic, or the next new one.

    Skipped passages are passed over either way. For a typed topic, so are
    the passages you've been asked about in this session, so typing the same
    topic again moves on to the next-best passage (one question per passage
    per session). Picking a passage starts its count of question-writing
    tries again at 0, and settles whether this turn is typed or multiple
    choice (``type_for_turn()``).

    Args:
        state: Needs ``topic``, and reads ``answer_type`` (typed if missing).
        runtime: Gives the database connection, as ``runtime.context.conn``,
            and the session id.

    Returns:
        ``{"passage_id": ..., "write_tries": 0, "nothing_new": ...,
        "turn_type": ...}``.
        ``passage_id`` is ``None`` when no passage is close enough to the
        typed topic (``nothing_new`` False), or every close one was asked
        this session or skipped (``nothing_new`` True).

    Raises:
        ValueError: From ``next_new_passage()``, if every passage has been
            asked about or skipped.
    """
    conn = runtime.context.conn
    topic = state["topic"]
    nothing_new = False
    if topic is None:
        # "You choose": the first passage in book order with no question
        # asked yet; next_new_passage() already leaves skipped ones out.
        passage_id = next_new_passage(conn)["id"]
    else:
        # A typed topic: search() gives up to 3 (score, passage) pairs, best
        # first, only those above the cut-off (PLAN.md › Topic search). Take
        # the best one that isn't skipped or already asked this session.
        # "|" joins two sets. next(..., None) gives the first item of the
        # generator, or None when it has none, which the routing function
        # sends to "topic_not_covered".
        results = search(conn, topic)
        session_id = runtime.context.session_id  # this run's id, e.g. "3f9a…"
        asked = passages_asked_in_session(conn, session_id)  # a set, e.g. {12, 13}
        skipped = skipped_passage_ids(conn)  # a set, e.g. {40}
        left_out = asked | skipped  # "|" joins two sets: {12, 13, 40}

        # next(..., None) means: give the first item from the list that search()
        # creates which is also not left out, and if no such passage is found,
        # return None.
        passage_id = next(
            (passage["id"] for _score, passage in results if passage["id"] not in left_out),
            None,
        )
        # Close passages exist, but every one was left out: nothing NEW on
        # this topic this session (rather than nothing close at all).
        nothing_new = passage_id is None and bool(results)
    # Counting this session's attempts, instead of keeping a turn counter in
    # the state, gives the same answer if a skipped passage brings us back here.
    answered = count_session_attempts(conn, runtime.context.session_id)
    turn_type = type_for_turn(state.get("answer_type", "typed"), answered)
    return {
        "passage_id": passage_id,
        "write_tries": 0,
        "nothing_new": nothing_new,
        "turn_type": turn_type,
    }


def pick_question(state: State, runtime: Runtime[Context]) -> dict:
    """Pick the passage's next unused question of the turn's type, writing a pool if it's empty.

    Each time it writes, it adds 1 to ``write_tries``. A write that saves no
    question (no quote passed its check) and a write whose LLM answer was
    unusable (``UnusableAnswer``, e.g. 2 questions instead of 3) both leave
    the pool empty, so both count as a failed try. The routing function then
    sends the graph back here to write once more, or on to
    ``fall_back_to_typed`` (multiple choice) or ``skip_passage`` (typed).

    The question is only picked here, not marked used: ``grade`` marks it
    after the answer is graded, so a question you stop before answering
    comes back next session.

    Args:
        state: Needs ``passage_id`` and ``write_tries``, and reads
            ``turn_type`` (typed if missing).
        runtime: Gives the database connection.

    Returns:
        ``{"question_id": ..., "write_tries": ...}``. ``question_id`` is
        ``None`` when the pool is still empty after writing.
    """
    conn = runtime.context.conn
    passage_id = state["passage_id"]
    write_tries = state["write_tries"]
    turn_type = state.get("turn_type", "typed")
    question = next_unused_question(conn, passage_id, turn_type)
    if question is None:
        # The pool is empty: one LLM call writes 3 questions, and the ones
        # whose quote is really in the passage are saved. write_questions()
        # returns Question objects, which have no id, so the pool is read
        # again to get a saved row.
        write_tries += 1
        # Functions are values in Python, so the right writer can be picked
        # here and called below. Both take the same arguments.
        write = write_mc_questions if turn_type == "mc" else write_questions
        try:
            write(conn, get_passage(conn, passage_id))
        except UnusableAnswer:
            # The LLM's answer couldn't be used, so nothing was saved: the
            # pool stays empty, and this try counts as failed. Any other
            # error (free limit reached, a bug) still stops the turn.
            pass
        question = next_unused_question(conn, passage_id, turn_type)
    return {"question_id": None if question is None else question["id"], "write_tries": write_tries}


def fall_back_to_typed(state: State, runtime: Runtime[Context]) -> dict:
    """Make this a typed turn, because no usable multiple-choice question could be written.

    Skipping a passage is for good, and one that gives poor MC questions may
    still give good typed ones. So the passage gets its 2 typed tries first,
    and only if those fail too is it skipped.

    Args:
        state: Needs ``passage_id``.
        runtime: Unused; every node takes it.

    Returns:
        ``{"turn_type": "typed", "write_tries": 0}``: ``pick_question`` then
        starts again with the typed pool.
    """
    logger.warning(
        "No usable multiple-choice question for passage %s in %s tries. Asking a typed one.",
        state["passage_id"],
        MAX_WRITE_TRIES,
    )
    return {"turn_type": "typed", "write_tries": 0}


def ask(state: State, runtime: Runtime[Context]) -> dict:
    """Pause 1: hand the question out to whoever runs the graph, and take your answer back in.

    The graph stops at ``interrupt()``, so it works the same whether the
    caller is the terminal (``scripts/study.py``) or, later, the browser.
    The caller shows the question and refuses an empty answer before
    resuming; ``grade_answer()`` refuses one too, loudly.

    Args:
        state: Needs ``question_id``.
        runtime: Gives the database connection.

    Returns:
        ``{"answer": ...}``: what the caller resumed with. For a
        multiple-choice question that's the position of your pick, from 0.
    """
    # A harmless read: it runs again on resume, and gives the same question.
    question = get_question(runtime.context.conn, state["question_id"])
    # pause 1.
    # 1. Call interrupt() with what the caller needs to show you:
    #    {"pause": "answer", "question": <the question's text>}.
    #    1st run: the graph stops here. On resume: interrupt() returns your answer.
    #    A multiple-choice question adds "options", the 4 texts in order. Only
    #    the texts: the note goes to the caller, and it mustn't give away which
    #    one is right before you've answered.
    note = {"pause": "answer", "question": question["text"]}
    if question["type"] == "mc":
        note["options"] = [option.text for option in load_options(question)]
    answer = interrupt(note)
    # 2. Return the answer under the "answer" key.
    return {"answer": answer}


def grade(state: State, runtime: Runtime[Context]) -> dict:
    """Grade the answer, by the LLM or in code, then mark the question as asked.

    The question's own type decides: a typed answer goes to the LLM grader,
    a multiple-choice pick is compared with the right option.

    Args:
        state: Needs ``question_id`` and ``answer``.
        runtime: Gives the database connection.

    Returns:
        ``{"result": ...}``: the ``GradedAnswer`` (attempt id, grade, supported, reused).

    Raises:
        FreeLimitReached: From the LLM wrapper, when Groq's free tier runs out.
    """
    conn = runtime.context.conn
    question = get_question(conn, state["question_id"])
    # The session id is saved with the attempt, so pick_passage can tell
    # which passages were asked this session.
    session_id = runtime.context.session_id
    if question["type"] == "mc":
        result = grade_pick(conn, question, state["answer"], session_id)
    else:
        result = grade_answer(conn, question, state["answer"], session_id)
    # Only now, with the grade saved, does the question count as asked.
    mark_question_used(conn, question["id"])
    return {"result": result}


def pack_shown(
    conn: sqlite3.Connection, passage_id: int, question_id: int, result: GradedAnswer
) -> dict:
    """Pack what a graded turn shows into one plain dict: the grade, your feedback, the passage.

    ``show`` calls it after a grade, and ``save_feedback`` calls it again
    after you give your grade or flag the question, so the screen always
    reflects what's saved. Everything in it is already in the form it's
    shown in, so the caller never looks anything up or formats a page number.

    Args:
        conn: An open connection.
        passage_id: The turn's passage (the state only holds its id).
        question_id: The turn's question, to read its flag.
        result: The turn's ``GradedAnswer``.

    Returns:
        One of two kinds, both with the passage and your feedback:

        - ``"kind": "graded"``: ``verdict`` (the tutor's), ``reused``, and the
          lists ``missing``, ``wrong``, ``extras`` and ``quotes`` (what the
          grade rests on).
        - ``"kind": "no_support"``: ``message``, PLAN.md's "I couldn't find
          support for this grade", shown instead of the tutor's grade.

        Both also carry (M3 concept "Capturing your feedback"):
        ``your_verdict`` (yours, or ``None``), ``grade_choices`` (what the
        grade picker offers), and ``flag`` (``{"reason": <label>, "note":
        ...}`` or ``None``).

        And ``ask_agreement`` (M3 concept "Measuring the grader"): True when
        this grade is in the grading report's fixed sample and you haven't
        answered "Is this grade right?" yet. The page and the terminal then
        ask it before anything else, and ``wait_for_next`` refuses a reply
        that doesn't answer it. Always False for "no_support": an
        unsupported grade is never sampled.

        A multiple-choice turn (M3 concept "Multiple-choice questions") is
        always "graded", and adds ``options``: one ``{"text", "why_wrong",
        "picked"}`` per option, in order, where ``why_wrong`` is ``None``
        for the right one. Its ``grade_choices`` is empty: "Grade is wrong"
        doesn't apply.

        ``"passage"`` is ``{"section": "1.3.1.2 Classification", "pages":
        "23–24", "text": ...}``.
    """
    passage = get_passage(conn, passage_id)
    # The printed page numbers, e.g. "23", or "23–24" when the passage runs
    # onto the next page.
    pages = passage["page_label"]
    if passage["end_page_label"] != pages:
        pages += f"–{passage['end_page_label']}"
    shown_passage = {
        "section": f"{passage['number']} {passage['title']}",
        "pages": pages,
        "text": passage["text"],
    }
    flag = get_flag(conn, question_id)
    # The tutor's verdict counts only if its quotes checked out.
    tutor_verdict = result.grade.verdict if result.supported else None
    # The sample's ask is pending until a sampled mark is saved for this
    # attempt. It's worked out from the database each time, so after
    # save_feedback saves your answer, packing again turns it off.
    mark = get_mark(conn, result.attempt_id)
    answered = mark is not None and bool(mark["sampled"])
    question = get_question(conn, question_id)
    is_mc = question["type"] == "mc"
    feedback = {
        "your_verdict": result.your_verdict,
        "grade_choices": [] if is_mc else grade_choices(tutor_verdict, result.your_verdict),
        # The label, not the saved id: it's ready to show as it is.
        "flag": None
        if flag is None
        else {"reason": FLAG_REASONS[flag["reason"]], "note": flag["note"]},
        "ask_agreement": is_sampled(conn, result) and not answered,
    }
    if not result.supported:
        # The grade's quotes weren't all found in the passage (or it had none),
        # so the grade can't be trusted and isn't shown (PLAN.md › Quotes
        # checked in code). The passage still is, and so is your own grade.
        return {
            "kind": "no_support",
            "message": "I couldn't find support for this grade.",
            **feedback,
            "passage": shown_passage,
        }
    grade = result.grade
    # Now that it's answered, every option is shown with why it's wrong. The
    # attempt saved your pick's text, and no two options are the same.
    options = {}
    if is_mc:
        picked = get_attempt(conn, result.attempt_id)["answer"]
        options["options"] = [
            {**option.model_dump(), "picked": option.text == picked}
            for option in load_options(question)
        ]
    # list(...) copies each list, so the dict holds plain lists of its own.
    # "**feedback" copies the feedback dict's three keys into this one.
    return {
        "kind": "graded",
        "verdict": grade.verdict,
        "reused": result.reused,
        "missing": list(grade.missing),
        "wrong": list(grade.wrong),
        "extras": list(grade.extras),
        "quotes": list(grade.quotes),
        **options,
        **feedback,
        "passage": shown_passage,
    }


def show(state: State, runtime: Runtime[Context]) -> dict:
    """Pack what the turn shows: the grade (or "no support found"), your feedback and the passage.

    It prints nothing (see "Nothing is printed" above); ``pack_shown()`` does
    the packing.

    Args:
        state: Needs ``passage_id``, ``question_id`` and ``result``.
        runtime: Gives the database connection.

    Returns:
        ``{"shown": ...}``: what ``pack_shown()`` packed.
    """
    conn = runtime.context.conn
    return {"shown": pack_shown(conn, state["passage_id"], state["question_id"], state["result"])}


def not_covered(state: State, runtime: Runtime[Context]) -> dict:
    """Pack why the typed topic gave no passage: nothing close, or nothing new this session.

    "The material doesn't cover this" is PLAN.md's fallback message. When
    close passages exist but you've already been asked about each one this
    session, that message would be wrong, so it says so instead. Either way
    the session goes on: the next pause asks for another topic.

    The message is written here, once, so the page and the terminal say the
    same words.

    Args:
        state: Needs ``topic`` and ``nothing_new``.
        runtime: Unused; every node takes it.

    Returns:
        ``{"shown": {"kind": "not_covered", "message": ...}}``: no grade and
        no passage, only the message.
    """
    if state["nothing_new"]:
        message = f"Nothing new on {state['topic']!r} this session: you've had every close passage."
    else:
        message = f"The material doesn't cover this: {state['topic']!r}."
    return {"shown": {"kind": "not_covered", "message": message}}


def skip_passage(state: State, runtime: Runtime[Context]) -> dict:
    """Skip a passage for good after its questions failed twice, so it's never picked again.

    Args:
        state: Needs ``passage_id``.
        runtime: Gives the database connection.

    Returns:
        ``{}``: the skip is saved in the database, not the state.
    """
    passage_id = state["passage_id"]
    reason = f"no question passed its quote check in {MAX_WRITE_TRIES} tries"
    save_skip(runtime.context.conn, passage_id, reason)
    # A warning on the console, not something the page shows: the next
    # passage's question simply appears, and the skip is saved for good.
    # logging fills in the %s placeholders itself, only if it prints the line.
    logger.warning("Skipping passage %s: %s. Picking another one.", passage_id, reason)
    return {}


def ask_book(state: State, runtime: Runtime[Context]) -> dict:
    """Answer the question you typed for Ask the book, and pack what the screen shows for it.

    It runs Ask the book's own graph (``tutor.graph.agent``) from start to
    end, inside this one step: that graph never pauses, so the study loop
    simply waits for it, then goes back to the pause after the turn.

    Args:
        state: Needs ``book_question``.
        runtime: Gives the database connection and the session id, which the
            agent's graph uses too (the ask is saved under this session).

    Returns:
        ``{"book_answer": ...}``: what ``shown_answer()`` packed, or, if the
        LLM's reply couldn't be used, ``"kind": "failed"`` with a message, so
        a broken reply costs this one question and not the whole session.
    """
    question = state["book_question"]
    try:
        final = ask_the_book(build_agent_graph(), runtime.context, question)
    except UnusableAnswer as error:
        # Logged in full on the console; the page gets a short message. The
        # session goes on: you can ask again, or move to the next turn.
        logger.warning("Ask the book failed for %r: %s", question, error)
        message = "The LLM's reply couldn't be used, so there's no answer. Try asking again."
        return {"book_answer": {"question": question, "kind": "failed", "message": message}}
    return {"book_answer": shown_answer(runtime.context.conn, final)}


def save_feedback(state: State, runtime: Runtime[Context]) -> dict:
    """Save your feedback on the turn: your grade on its attempt, or a flag on its question.

    M3 concept "Capturing your feedback". It runs between two visits to the
    pause after a turn, like ``ask_book``, so you see the result on the
    same screen and can still ask the book, flag, or move on.

    It also saves your answer to "Is this grade right?" (M3 concept
    "Measuring the grader"): while ``shown["ask_agreement"]`` is True, the
    grade in ``feedback`` is that answer, and its mark is saved as sampled.

    Args:
        state: Needs ``feedback``, ``shown``, ``passage_id``, ``question_id``
            and ``result``.
        runtime: Gives the database connection.

    Returns:
        ``{"result": ..., "shown": ..., "feedback": None}``: ``result`` with
        your verdict in it (unchanged by a flag), ``shown`` packed again so
        the screen shows what was saved, and ``feedback`` cleared, so the
        next pause doesn't save it twice.

    Raises:
        ValueError: If the turn had no grade (a topic the material doesn't
            cover). ``result`` and ``question_id`` would then still be the
            previous turn's, so saving would mark the wrong attempt. The page
            and the terminal only offer feedback after a grade.
    """
    conn = runtime.context.conn
    feedback = state["feedback"]
    if state["shown"]["kind"] not in ("graded", "no_support"):
        raise ValueError("There's no grade on this turn to give feedback on.")
    result = state["result"]
    if "grade" in feedback:
        # While "Is this grade right?" is pending, a grade is its answer
        # (M3 concept "Measuring the grader"), so the mark is saved as
        # sampled. Afterwards, a grade is "Grade is wrong" as usual.
        sampled = state["shown"]["ask_agreement"]
        your_verdict = correct_grade(conn, result.attempt_id, feedback["grade"], sampled)
        # A GradedAnswer is frozen (it can't be changed in place), so
        # dataclasses.replace() makes a copy with one field changed.
        result = dataclasses.replace(result, your_verdict=your_verdict)
    if "flag" in feedback:
        flag = feedback["flag"]
        flag_question(conn, state["question_id"], flag["reason"], flag.get("note"))
    shown = pack_shown(conn, state["passage_id"], state["question_id"], result)
    return {"result": result, "shown": shown, "feedback": None}


def wait_for_next(state: State, runtime: Runtime[Context]) -> dict:
    """Pause 2: hand out what the turn shows, then take a topic, "You choose", a question, or stop.

    It's the same choice as at the start of a session. Your reply sets the
    next turn's ``topic``, so a new topic leads somewhere new (and the same
    topic typed again moves on to its next-best passage). During this pause
    you can also ask the book a question (M2): the reply then carries
    ``"ask"``, the routing function sends it to ``ask_book``, and this pause
    comes round again with the answer. "Grade is wrong" and "Flag" (M3) work
    the same way: the reply carries ``"grade"`` or ``"flag"``, and
    ``save_feedback`` saves it before this pause comes round again.

    On a grade in the grading report's fixed sample (M3 concept "Measuring
    the grader"), the first reply must answer "Is this grade right?": it
    carries ``"grade"``, and ``save_feedback`` saves it as a sampled mark.

    Both paths into this node write ``shown`` first (``show`` after a grade,
    ``not_covered`` otherwise), so the note always describes this turn.

    Args:
        state: Needs ``shown``, and reads ``book_answer`` if there is one;
            it hands both out with the pause.
        runtime: Unused; every node takes it.

    Returns:
        ``{"stop": ..., "topic": ..., "book_question": ..., "feedback": ...,
        "book_answer": None}``: the first four from the caller's reply;
        ``book_answer`` is cleared once it has been handed out.

    Raises:
        ValueError: If "Is this grade right?" is pending and the reply
            doesn't answer it (it has no ``"grade"``).
    """
    # pause 2.
    # 1. Call interrupt() with {"pause": "next", "shown": <what to show>,
    #    "book_answer": <the last question's answer, or None>}. Reading the
    #    state is a harmless read: on resume this line runs again and reads
    #    the same values. .get(), because book_answer only exists once
    #    ask_book or this node has written it.
    #    On resume, it returns the caller's reply: a dict like
    #    {"stop": False, "topic": "gradient descent"}. "topic": None means
    #    "You choose"; "stop": True means end the session; an "ask" key holds
    #    a question for Ask the book; a "grade" or "flag" key holds feedback.
    reply = interrupt(
        {"pause": "next", "shown": state["shown"], "book_answer": state.get("book_answer")}
    )
    # 2. A grade in the fixed sample (M3 concept "Measuring the grader") must
    #    be answered before anything else: a sample you could skip would
    #    lose the grades you weren't sure about, and lean the agreement the
    #    same way as counting only your corrections. The page and the
    #    terminal only offer the answer then, so a reply without "grade" is
    #    a bug in the caller. Raising here leaves the session paused where
    #    it was: the checkpointer still holds the state from before.
    #    .get(), because not_covered's shown has no feedback keys.
    if state["shown"].get("ask_agreement") and "grade" not in reply:
        raise ValueError(
            "This grade is in the grading report's sample: "
            "answer 'Is this grade right?' before moving on."
        )
    # 3. Return the reply's "stop", "topic", "ask" (as book_question) and
    #    feedback, so the routing function can choose, and clear book_answer:
    #    it's been shown. The feedback dict keeps only the "grade" and "flag"
    #    keys the reply has; an empty one becomes None ("no feedback").
    feedback = {key: reply[key] for key in ("grade", "flag") if key in reply}
    return {
        "stop": reply["stop"],
        "topic": reply["topic"],
        "book_question": reply.get("ask"),
        "feedback": feedback or None,
        "book_answer": None,
    }


def schedule(state: State, runtime: Runtime[Context]) -> dict:
    """Decide when the turn's passage comes back, now that its grade is final.

    M4 concept "Scheduling with FSRS". It runs when you press Next or Stop,
    so after your last chance to correct the grade or flag the question.
    ``schedule_answer()`` reads both back from the database, and makes sure
    an answer never counts twice.

    Args:
        state: Needs ``shown``, and ``result`` after a grade.
        runtime: Gives the database connection.

    Returns:
        ``{}``: the schedule lives in the database, not the state.
    """
    # A topic the material doesn't cover had no question, so there's nothing
    # to schedule: result would still be the turn before's.
    if state["shown"]["kind"] in ("graded", "no_support"):
        schedule_answer(runtime.context.conn, state["result"].attempt_id)
    return {}
