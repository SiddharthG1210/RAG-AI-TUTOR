# Study Tutor

An adaptive study tutor that quizzes you on your own study material.

It reads the material, writes one question at a time from a single passage, and grades your typed answer against that passage, showing it to you with its page and section number. It never adds facts from outside the material. It also schedules reviews with spaced repetition (FSRS) so you revisit each passage just before you'd forget it, and it notices which ideas you keep mixing up.

> **Status:** `v0.3.0`, your feedback and multiple choice, is out. On chapter 1 of the book, it asks one question at a time, typed or multiple choice, grades your answer, and shows the passage behind the question with its page, in the browser or the terminal. You can correct a grade or flag a bad question, and a grading report shows how often you agree with the tutor's grades. After a grade you can ask the book your own question: an agent searches the book up to 3 times and answers with citations, and every quote is checked against its passage. Next is `v0.4.0`, spaced reviews: the tutor works out when each passage is due, and a Review button, next to New passage, asks the ones that are waiting. See [PLAN.md](PLAN.md) for the roadmap to `v1.0.0`.

## How it's built
- **RAG:** PyMuPDF extracts the PDF's text, which is cut into passages. The passages are embedded locally (bge-small) and stored in SQLite, and a typed topic finds the closest ones by cosine similarity in NumPy.
- **Agentic loop:** LangGraph runs the study session and pauses while it waits for your answer. Plain code decides every step of the session. The LLM writes questions, grades typed answers, and answers "Ask the book" questions; multiple-choice answers are graded in code.
- **Agent:** "Ask the book" is a small LangGraph agent with one tool, `search_book`. The LLM decides what to search for, code runs each search and stops it after 3, and a last call writes the answer with citations that code checks quote by quote.
- **Scheduling:** the `fsrs` library turns each final grade into the day its passage should come back.
- **LLM:** Groq's free tier, through the `openai` SDK.
- **Storage:** SQLite. **Web:** a Gradio page, hosted in a FastAPI app.

## Run it locally
You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync                     # create .venv and install the exact versions in uv.lock
uv run pytest               # run the tests
copy .env.example .env      # then put your free Groq API key in .env
uv run python scripts/ingest.py --chapter 1   # load chapter 1 of the PDF in data/
uv run uvicorn tutor.api.main:create_app --factory   # study in the browser at http://127.0.0.1:8000
uv run python scripts/study.py                # or study in the terminal
uv run python scripts/ask.py "How is tagging different from classification?"   # ask the book one question
uv run python scripts/report.py               # print the grading report
```

## Study material
The first material is [*Dive into Deep Learning*](https://d2l.ai) by Aston Zhang, Zachary C. Lipton, Mu Li and Alexander J. Smola, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The book isn't included in this repo. Download [the PDF](https://d2l.ai/d2l-en.pdf) into `data/`.

## License
[AGPL-3.0-or-later](LICENSE), because the project uses PyMuPDF, which is AGPL-3.0 licensed.
