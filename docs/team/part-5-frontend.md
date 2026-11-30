# Part 5: The console (frontend) and the live demo

**Presenter:** Archie Bakshi

## Your part in one sentence

The website where people use the platform, and how to show it working in the presentation.

## Explain it simply

The backend does the work, but people need a simple way to see the results. The console is a
website at http://localhost:5173 that shows every run, every question and every checker's
verdict, in plain words.

## Tools

React 19 (builds the page), TypeScript (catches mistakes before the page runs), Vite (fast
development server), Tailwind CSS (styling), Recharts (charts), Vitest (80 tests). The console
talks to the backend API at port 8000.

## The screens

| Screen | What it shows |
|---|---|
| **Start here** (home) | The project in everyday words. Pick a run, see how many answers were right, flip through questions one by one with a one-line reason |
| Overview | Overall pass rate, latest run, recent runs |
| Experiments | Create an experiment and run it |
| Results | One run in detail: each question, expected and actual answer, every checker's verdict and reason, the diagnosis, the passages |
| Analysis | Compare runs, Why answers fail, Retrieval, Consistency, Speed & cost |

**Live API vs Demo data** (switch at top right): Live shows real data from the backend. Demo
uses sample data built into the website and shows a warning on every page. Demo runs are marked
**Simulated** so nobody mistakes them for real results.

**The five answer labels:** Right (Passed), Checkers disagree, Wrong, Not marked (Not scored),
No answer (Crashed).

## The live demo (practise this)

1. Run `python run.py`. Wait for "Console: http://localhost:5173".
2. Open the page. **Start here** shows a real run: "Qwen3 4B, looks up 3 pages first",
   **18 out of 60** marked right by every checker.
3. Click a red square (a wrong answer). Show "The AI said", "The right answer" and "Why?".
4. Change the dropdown to "Qwen3 4B, answers from memory" and show the score drop.
5. Click **Open the researcher view**, go to **Results**, open a question and show
   "What the checks said".
6. Go to **Analysis, Why answers fail** to show failures grouped by cause.

If the backend is not running, switch to **Demo data** and say clearly that it is sample data.

## Files to open

- `frontend/src/App.tsx` (routes), `components/Layout.tsx` (menu).
- `frontend/src/pages/StartHerePage.tsx` and `lib/simple.ts` (the simple home page).
- `frontend/src/pages/ResultsPage.tsx`, `AnalysisPage.tsx`.
- `frontend/src/lib/derived.ts` (`testCaseVerdict`: how the five labels are decided).
- `frontend/README.md` (concepts and code structure).

## Numbers to remember

- 5 menu items (Start here + 4 researcher screens), 5 Analysis tabs, 5 answer labels.
- 80 frontend tests; ESLint clean; production build works.
- Top-3 Qwen run: 18 right, 21 checkers disagree, 21 wrong.

## Questions you may get

1. **Why "Checkers disagree" instead of just "Wrong"?** Many of those answers are right but worded
   differently (exact match fails, AI judge passes). Calling them wrong would hide that.
2. **Where does the data come from?** From the backend API in Live mode, or bundled sample files
   in Demo mode. It never switches to demo data by itself.
3. **Why does Start here say 18/60 but the findings say 58%?** 18/60 counts answers that **every**
   checker accepted, including strict exact match. 58% is the AI judge alone. That gap is one
   of our main findings.
4. **Why React and TypeScript?** React makes interactive pages from small components; TypeScript
   catches type mistakes before the page runs.
5. **How do you know the website is correct?** 80 automated tests, including tests that the
   Start here page uses exactly the same verdicts as the Results page.
6. **What does "Simulated" mean?** The run used a pretend model and fake search, only to test the
   platform. Its numbers are not real model results.
