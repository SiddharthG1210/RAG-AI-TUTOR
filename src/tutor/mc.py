"""Multiple-choice questions: the shape the LLM writes, and the chain from a passage to its MC pool.

M3 concept "Multiple-choice questions". One LLM call writes 3 questions
about one passage, each with the right answer, 3 wrong options and why each
of those is wrong. All the LLM work happens here, before the question is ever
asked: code already knows the right option, so grading a pick needs no LLM.

The chain (the same as ``tutor.questions``' for typed questions, with one
more step, the shuffle):

    one passage row (id, number, title, text)
       │ 1. build the messages: the prompt's instructions + the passage
       │    (+ its earlier questions, typed and MC)
    messages for the LLM
       │ 2. one LLM call, forced into the MCQuestionSet shape
    MCQuestionSet: 3 × {quote, question, answer, 3 × {text, why_wrong}}
       │ 3. the checks, per question: the quote, the wording, the options
    the questions that passed (0 to 3)
       │ 4. shuffle each one's answer in among its wrong options
    PoolQuestion: {question, 4 options in order, which one is right, quote}
       │ 5. save them as the passage's MC pool
    up to 3 checked questions in the questions table, with type = 'mc'

**Why code shuffles.** An LLM asked for "4 options and the number of the
right one" can fail in two ways: it tends to favour some positions for the
right answer, and it can write a number that points at the wrong option. So
it's never asked for a position. It writes the answer in a field of its own,
and code picks the place at random and remembers it.

**What the checks can't tell.** The quote check proves the quote is in the
passage, not that the answer is right or that every wrong option is wrong.
Flags catch that (M3 concept "Capturing your feedback").
"""

import random
import re
import sqlite3
from dataclasses import dataclass

from pydantic import BaseModel, Field

from tutor.config import get_settings
from tutor.db import list_questions, save_mc_questions
from tutor.llm import complete_structured, load_prompt
from tutor.questions import cut_source_phrase, mentions_the_source
from tutor.quotes import normalize, quote_in_passage

MC_REASONING = "low"
"""How hard gpt-oss thinks before writing. Its thinking tokens count toward
the free-tier limits, so it starts at the typed question writer's setting."""

REFERS_TO_OPTIONS = re.compile(
    r"\b(?:all|none|both|neither|any)\s+of\s+(?:the\s+above|these|them)\b", re.IGNORECASE
)
"""An option about the other options ("all of the above"), which makes no sense
once they're shuffled. The prompt forbids it; ``options_are_usable()`` checks."""


class WrongOption(BaseModel):
    """One wrong option: a mistake a learner could really make, and why it's wrong."""

    # As in tutor.questions, the docstrings and descriptions of these three
    # classes go into the JSON Schema that's sent to the LLM, so they're
    # instructions for it too. Notes for developers are in comments.
    text: str = Field(description="the option itself, about as long as the answer")
    why_wrong: str = Field(
        description="for a learner who picked it: what the mistake is and what's true instead"
    )


class MCQuestion(BaseModel):
    """One multiple-choice question about a passage, written in field order."""

    # The ORDER of the fields matters, as it does in tutor.grading.Grade: the
    # LLM writes left to right and reads what it has already written. The
    # quote comes first, so the question and the answer are built on words
    # that are really in the passage. The wrong options come last, so each
    # is written with the right answer already in front of the LLM.
    quote: str = Field(description="the passage's words that make the answer right, copied exactly")
    question: str = Field(description="the question itself")
    answer: str = Field(description="the one right answer")
    # Pydantic refuses any other number of wrong options. strict_schema()
    # drops the rule from the request, so the prompt says "exactly 3" too.
    wrong_options: list[WrongOption] = Field(
        min_length=3, max_length=3, description="exactly 3 wrong options"
    )


class MCQuestionSet(BaseModel):
    """What one call returns: exactly 3 multiple-choice questions about one passage."""

    questions: list[MCQuestion] = Field(min_length=3, max_length=3)


class Option(BaseModel):
    """One of the 4 options as it's saved and shown.

    A Pydantic model, though the LLM never writes it, because it's stored as
    JSON: Pydantic turns it into JSON and checks it on the way back.

    Attributes:
        text: The option.
        why_wrong: Why it's wrong, or ``None`` for the right one.
    """

    text: str
    why_wrong: str | None


@dataclass(frozen=True)
class PoolQuestion:
    """A checked question with its options in their final order, ready to save.

    Attributes:
        question: The question itself.
        options: The 4 options, in the order you'll see them.
        correct_option: The right one's position in ``options``, from 0 to 3.
        quote: The passage's words the answer rests on.
    """

    question: str
    options: list[Option]
    correct_option: int
    quote: str


def options_are_usable(question: MCQuestion) -> bool:
    """Whether a question's 4 options can be shown, as far as code can tell.

    Args:
        question: A question as the LLM wrote it.

    Returns:
        False if an option is empty, two are the same, one mentions the
        passage (which you don't see while answering), or one refers to the
        others ("all of the above"). Whether each wrong option really is
        wrong is a question of meaning, which code can't check.
    """
    texts = [question.answer, *(option.text for option in question.wrong_options)]
    # normalize() is the quote check's tidying (capitals, quote marks, dashes,
    # spaces), so "A label." and "a  label." count as the same option. A
    # set keeps each distinct value once: fewer than 4 means a repeat.
    tidied = {normalize(text) for text in texts}
    if len(tidied) < len(texts) or "" in tidied:
        return False
    return not any(mentions_the_source(text) or REFERS_TO_OPTIONS.search(text) for text in texts)


def shuffle_options(question: MCQuestion, rng: random.Random) -> PoolQuestion:
    """Put the right answer in a random place among the wrong options, and note where it went.

    Args:
        question: A question that passed the checks.
        rng: The source of randomness. ``random.Random(7)`` always gives the
            same order, which is what the tests use.

    Returns:
        The question with its 4 options in their final order. The order is
        saved, so a question looks the same however often it's shown.
    """
    right = Option(text=question.answer, why_wrong=None)
    options = [Option(text=o.text, why_wrong=o.why_wrong) for o in question.wrong_options]
    # randrange(4) gives 0, 1, 2 or 3, each equally likely. Moving only the
    # right one is enough: that's the one whose place must not be guessable.
    position = rng.randrange(len(options) + 1)
    options.insert(position, right)
    return PoolQuestion(question.question, options, position, question.quote)


def write_mc_questions(
    conn: sqlite3.Connection, passage: sqlite3.Row, rng: random.Random | None = None
) -> list[PoolQuestion]:
    """Write MC questions for one passage, keep the ones that pass the checks, and save them.

    Args:
        conn: An open connection.
        passage: A row from ``list_passages()`` or ``get_passage()``, with
            ``id`` and ``text``.
        rng: The randomness for the shuffle; a fresh one if not given.

    Returns:
        The questions that passed (0 to 3), already saved in the passage's
        MC pool.

    Raises:
        FreeLimitReached: If Groq's free tier stops the call.
        UnusableAnswer: If the LLM's answer can't be used, e.g. 2 wrong
            options instead of 3.
    """
    # 1. Build the messages: the prompt file is the "system" message, and the
    #    "user" message carries the passage. The earlier questions include
    #    the typed ones, because an MC question that repeats a typed one
    #    would show you its answer.
    prompt = load_prompt("mc_writer")
    user_message = f"Passage:\n{passage['text']}"
    earlier = list_questions(conn, passage["id"])
    if earlier:
        listed = "\n".join(f"- {row['text']}" for row in earlier)
        user_message += f"\n\nQuestions already written for this passage:\n{listed}"
    messages = [
        {"role": "system", "content": prompt.text},
        {"role": "user", "content": user_message},
    ]

    # 2. One LLM call, forced into the MCQuestionSet shape (Groq strict mode).
    question_set = complete_structured(
        conn,
        messages,
        MCQuestionSet,
        model=get_settings().question_model,
        reasoning_effort=MC_REASONING,
        purpose="mc_questions",
    )

    # 3. The checks. First cut "according to the passage" from each question,
    #    as for typed ones; then keep a question only if its quote is really
    #    in the passage, it no longer mentions the passage, and its options
    #    can be shown.
    cut = [
        q.model_copy(update={"question": cut_source_phrase(q.question)})
        for q in question_set.questions
    ]
    kept = [
        q
        for q in cut
        if quote_in_passage(q.quote, passage["text"])
        and not mentions_the_source(q.question)
        and options_are_usable(q)
    ]

    # 4. Shuffle each one's options.
    rng = rng or random.Random()
    pool = [shuffle_options(q, rng) for q in kept]

    # 5. Save them, with the prompt's version. With none kept, nothing is
    #    saved, and the caller decides what to do.
    save_mc_questions(conn, passage["id"], pool, prompt.version)
    return pool
