# Team guide: the project in 6 parts

This folder prepares every team member to explain the project at the final evaluation.
The project is divided into **6 parts**. Each member owns one part for the presentation:
they read its guide, learn its numbers, and answer questions on it.

| # | Part | Presenter | Guide |
|---|---|---|---|
| 1 | System architecture, API and reproducibility | Sai Venkat | [part-1-architecture.md](part-1-architecture.md) |
| 2 | Answer checking (evaluators) and judge reliability (EXP-003) | Anushka Jain | [part-2-evaluation.md](part-2-evaluation.md) |
| 3 | Search (retrieval) and the RAG pipeline | Venu Yadav | [part-3-retrieval.md](part-3-retrieval.md) |
| 4 | AI models, prompts, speed and consistency | Harshavardhan | [part-4-models.md](part-4-models.md) |
| 5 | The console (frontend) and the live demo | Archie Bakshi | [part-5-frontend.md](part-5-frontend.md) |
| 6 | Failure diagnosis, robustness (EXP-002) and statistics | Akshit Gupta | [part-6-diagnosis-robustness.md](part-6-diagnosis-robustness.md) |

This table says who **presents** which part. What each person actually did on the project is
written by that person in [CONTRIBUTIONS.md](../../CONTRIBUTIONS.md).

## Everyone must know this (5 minutes)

**The project in one sentence.** A test lab that asks an AI questions with known answers,
grades every answer with several independent checkers, and, when an answer is wrong, tells us
which step went wrong.

**The story.** Think of an open-book exam. The student (the AI model) gets a question, looks up
pages in a book (**retrieval**), then writes an answer (**generation**). A good teacher does not
just mark it wrong. They ask: did the student open the wrong page, or read the right page and
still write a bad answer? And is my own marking fair? Our platform is that teacher.

**The five steps.**

1. **Questions:** 60 questions from SQuAD (a Stanford dataset of questions about Wikipedia
   paragraphs, with known answers).
2. **Retrieve:** search 378 text chunks and take the top 1 or top 3.
3. **Generate:** a local AI model (Qwen 3 4B or Gemma 3 1B, run with Ollama) writes the answer.
4. **Evaluate:** several checkers grade the answer (exact match, SQuAD match, AI judge, faithfulness judge).
5. **Diagnose:** decide which step caused a failure (search, writing, or grading).

**The three experiments.**

| Experiment | Question | Main result |
|---|---|---|
| EXP-001 | How reliable are the model and the search? | Looking things up raised correct answers from 13% to 58% (AI judge, Qwen 4B) |
| EXP-002 | Does it break under small changes? | Rewording a question changed about 1 in 5 results; reordering passages only 5% |
| EXP-003 | Can we trust the AI judge? | Judge was consistent (0 changes on a re-grade); rubric v2 fixed one bug but did not improve agreement |

**The main lesson.** The same answers scored 30% (exact match), 43% (SQuAD match) or 58% (AI
judge). How you grade decides the number, so you must check the grader too.

**Honest limits (say these if asked).** Only 60 questions, so small differences cannot be
proven. The AI judge has not yet been compared with human grading; the 238-answer labelling
sheet is ready, and that is the next step.

**Tools.** Python 3.13, FastAPI, Pydantic, Ollama, Qwen 3 4B, Gemma 3 1B, nomic-embed-text,
React + TypeScript, Vite, Tailwind, Recharts. 649 automated tests (571 backend, 78 frontend).
Runs on a laptop with an RTX 3050 (6 GB), no paid API.

## How to prepare (3 days)

- **Day 1:** read this page and your own guide. Run the project (`python run.py`, then open
  http://localhost:5173) and click through the **Start here** page.
- **Day 2:** open the files listed in your guide and find each thing it mentions. Learn your
  "numbers to remember" by heart.
- **Day 3:** two people quiz each other with the questions at the end of each guide. Answer out
  loud, in your own words, without reading.

**Rules for the evaluation.**

- If you do not know an answer, say so and say where you would look. Never guess a number.
- Talk about the part you own. If asked about another part, give the one-line summary from this
  page and say who owns it.
- If asked who did what, answer truthfully, using CONTRIBUTIONS.md.

More detail: the [project guide PDF](../submission/Project_Guide.pdf) explains everything in
simple words, and the [technical report](../PROJECT_TECHNICAL_UNDERSTANDING.md) has the full
detail.
