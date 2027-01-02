"""The study loop's wiring: which steps exist, in what order they run, and where it forks.

M1 concepts "The study loop: state, nodes, edges", "Conditional edges" and
"Pausing for your answer"; M2 "Answers grounded in several passages"; M3
"Capturing your feedback" and "Multiple-choice questions"; M4 "Scheduling with
FSRS" and "New and Review".
``StateGraph`` is LangGraph's builder. You tell it the state's shape
(``State``) and the context's shape (``Context``), add each node under a
name, and draw edges between the names. ``START`` and ``END`` are LangGraph's
two fixed ends. ``compile()`` checks the wiring (for example, that every edge
points at a node that exists) and gives back the runnable graph.

A plain edge (``add_edge``) always goes to the same node. A conditional edge
(``add_conditional_edges``) calls a routing function right after its node
finishes: the function reads the state and returns the name of the node to
run next. Routing is plain Python, so it costs no tokens (PLAN.md › Design
rules: code is in charge).

    START → catch_up → pick_passage (M4)

            pick_passage ─┬─ found one ──────────► pick_question
                          └─ nothing ────────────► nothing_to_ask → wait_for_next

            pick_question ─┬─ got one ──► ask_question → grades → show_results → wait_for_next
                           ├─ none, 1st try ─────► pick_question (write once more)
                           ├─ none, 2nd try, MC ─► fall_back_to_typed → pick_question (M3)
                           └─ none, 2nd try ─────► skip_the_passage → pick_passage

            wait_for_next ─┬─ go on, or stop ────► schedule (M4)
                           ├─ a question ────────► ask_the_book → wait_for_next (M2)
                           └─ feedback ──────────► save_feedback → wait_for_next (M3)

            schedule ─┬─ go on ──────────────────► pick_passage (the next turn)
                      └─ stop ───────────────────► END

``ask_question`` and ``wait_for_next`` pause the graph with ``interrupt()``. A
paused graph's state is kept by the checkpointer, under the session's thread
id, until the caller resumes it (see ``scripts/study.py``).
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from tutor.graph.nodes import (
    MAX_WRITE_TRIES,
    ask,
    ask_book,
    catch_up,
    fall_back_to_typed,
    grade,
    nothing_to_ask,
    pick_passage,
    pick_question,
    save_feedback,
    schedule,
    show,
    skip_passage,
    wait_for_next,
)
from tutor.graph.state import Context, State

SAVED_TYPES = [("tutor.grading", "Grade"), ("tutor.grading", "GradedAnswer")]
"""Our own classes the checkpointer may rebuild when it loads a saved state.

A paused graph's state holds ``result``, a ``GradedAnswer`` with a ``Grade``
inside. LangGraph's serializer turns a state into bytes with msgpack, and
only rebuilds a class it was told about: rebuilding any class named in saved
bytes would let tampered bytes run code. Without this list it warns
("Deserializing unregistered type …") and will refuse in a future version."""


def make_checkpointer() -> InMemorySaver:
    """Make the checkpointer: where a paused graph's state waits until it's resumed.

    ``InMemorySaver`` keeps every saved state in a Python dict, keyed by
    thread id, so it lasts only while the program runs: enough for one
    terminal session. M6 swaps it for a SQLite checkpointer (``checkpoints.db``)
    so a session survives a restart.

    Returns:
        A checkpointer whose serializer may rebuild ``SAVED_TYPES``.
    """
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=SAVED_TYPES))


def route_after_pick_passage(state: State) -> str:
    """Choose what follows ``pick_passage``: pick a question, or say why there's nothing to ask.

    Args:
        state: The state just after ``pick_passage``; reads ``passage_id``.

    Returns:
        The next node's name: ``"pick_question"``, or ``"nothing_to_ask"``.
    """
    # 1. pick_passage found no passage (passage_id is None) → the node that
    #    says why: the material doesn't cover the topic, or the button you
    #    pressed has nothing behind it.
    if state["passage_id"] is None:
        choice = "nothing_to_ask"
    # 2. Otherwise → the node that picks a question.
    else:
        choice = "pick_question"
    return choice


def route_after_pick_question(state: State) -> str:
    """Choose what follows ``pick_question``: ask it, write again, try typed instead, or skip.

    Args:
        state: The state just after ``pick_question``; reads ``question_id``
            and ``write_tries``, and ``turn_type`` (typed if missing).

    Returns:
        The next node's name: ``"ask_question"``, ``"pick_question"``,
        ``"fall_back_to_typed"`` or ``"skip_the_passage"``.
    """
    # 1. There's a question (question_id isn't None) → the node that asks it.
    if state["question_id"] is not None:
        choice = "ask_question"
    # 2. No question, and fewer than MAX_WRITE_TRIES writes so far → back to
    #    pick_question, which writes once more.
    elif state["write_tries"] < MAX_WRITE_TRIES:
        choice = "pick_question"
    # 3. No multiple-choice question after MAX_WRITE_TRIES writes → the node
    #    that makes it a typed turn. That node resets write_tries, and the
    #    turn is typed from then on, so this can't go round in circles.
    elif state.get("turn_type") == "mc":
        choice = "fall_back_to_typed"
    # 4. No typed question after MAX_WRITE_TRIES writes → the node that skips
    #    the passage.
    else:
        choice = "skip_the_passage"
    return choice


def route_after_wait_for_next(state: State) -> str:
    """Choose what follows the pause after a turn: Ask the book, feedback, or scheduling.

    Args:
        state: The state just after ``wait_for_next``; reads ``stop``,
            ``book_question`` and ``feedback``.

    Returns:
        ``"ask_the_book"`` for a question, ``"save_feedback"`` for your grade
        or a flag, or ``"schedule"`` once you're done with this turn, whether
        you go on or stop.
    """
    # 1. You chose to stop (stop is True) → the node that schedules this
    #    turn's passage; route_after_schedule() then ends the session.
    if state["stop"]:
        choice = "schedule"
    # 2. You typed a question for the book → the node that answers it; then
    #    the same pause comes round again.
    elif state.get("book_question"):
        choice = "ask_the_book"
    # 3. You gave your grade or flagged the question → the node that saves
    #    it; then the same pause comes round again (M3).
    elif state.get("feedback"):
        choice = "save_feedback"
    # 4. Otherwise you're moving on → the same node, which leads to the next
    #    turn.
    else:
        choice = "schedule"
    return choice


def route_after_schedule(state: State) -> str:
    """Choose what follows ``schedule``: the next turn, or the end of the session.

    M4 concept "Scheduling with FSRS". Both ways out of a turn pass through
    ``schedule`` first, so a passage is scheduled whichever button you press.

    Args:
        state: The state just after ``schedule``; reads ``stop``.

    Returns:
        ``"pick_passage"`` for the next turn, or ``END`` (LangGraph's name for
        the end, the string ``"__end__"``) to stop.
    """
    return END if state["stop"] else "pick_passage"


def build_graph() -> CompiledStateGraph:
    """Build the study loop: add its nodes, draw its edges and forks, and compile it.

    Returns:
        The compiled graph, with a checkpointer. Start a session with
        ``graph.invoke({"topic": ..., "button": ..., "answer_type": ...},
        config, context=...)``: a topic, or the button "new" or "review" with
        ``"topic": None`` (typed if ``answer_type`` is left out). ``config``
        names its thread id, then resume each pause with
        ``graph.invoke(Command(resume=...), config, context=...)``.
    """
    builder = StateGraph(State, context_schema=Context)
    builder.add_node("catch_up", catch_up)
    builder.add_node("pick_passage", pick_passage)
    builder.add_node("pick_question", pick_question)
    builder.add_node("ask_question", ask)
    builder.add_node("grades", grade)
    builder.add_node("show_results", show)
    builder.add_node("nothing_to_ask", nothing_to_ask)
    builder.add_node("skip_the_passage", skip_passage)
    builder.add_node("fall_back_to_typed", fall_back_to_typed)
    builder.add_node("wait_for_next", wait_for_next)
    builder.add_node("ask_the_book", ask_book)
    builder.add_node("save_feedback", save_feedback)
    builder.add_node("schedule", schedule)
    builder.add_edge(START, "catch_up")
    builder.add_edge("catch_up", "pick_passage")
    builder.add_conditional_edges("pick_passage", route_after_pick_passage)
    builder.add_conditional_edges("pick_question", route_after_pick_question)
    builder.add_edge("nothing_to_ask", "wait_for_next")
    builder.add_edge("skip_the_passage", "pick_passage")
    builder.add_edge("fall_back_to_typed", "pick_question")
    builder.add_edge("ask_question", "grades")
    builder.add_edge("grades", "show_results")
    builder.add_edge("show_results", "wait_for_next")
    builder.add_conditional_edges("wait_for_next", route_after_wait_for_next)
    builder.add_edge("ask_the_book", "wait_for_next")
    builder.add_edge("save_feedback", "wait_for_next")
    builder.add_conditional_edges("schedule", route_after_schedule)

    return builder.compile(checkpointer=make_checkpointer())
