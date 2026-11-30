# Part 1: System architecture, API and reproducibility

**Presenter:** Sai Venkat

## Your part in one sentence

How the whole system fits together, how the website talks to the backend, and how we make
sure every result can be checked and repeated.

## Explain it simply

The project has three layers, like a restaurant:

- **Backend (the kitchen, Python):** does the real work. It runs experiments, talks to AI
  models, grades answers, diagnoses failures and saves everything.
- **API (the waiter, FastAPI):** carries requests from the website to the backend and brings
  results back, over HTTP.
- **Console (the dining room, React):** the website where people create experiments and read
  results.

One command, `python run.py`, sets everything up and starts the backend (port 8000) and the
console (port 5173).

## How it works

1. A user creates an **experiment**: which questions, which model, which search setting, which
   checkers.
2. The user presses **Run**. The API starts a **background job**, so the page does not freeze
   during a long run.
3. The backend runs every question through the pipeline (retrieve, generate, evaluate).
4. The result is saved as a **run** file in `experiments/`, with all the evidence.
5. The console reads the run back through the API and shows it.

## Reproducibility (making results trustworthy)

| Safeguard | Simple meaning |
|---|---|
| Fingerprints | Each dataset and setup gets a unique code (SHA-256 hash). If anything changes, the code changes, so two runs with secretly different settings are never compared. |
| Full evidence | Every prompt, passage, answer and verdict is saved. Raw runs are archived in `research/experiments/*/runs.tar.gz`. |
| Environment record | Each run records its settings and the model the server reported; the study runs also recorded the exact model version, seed and code commit. |
| Simulated label | Demo runs use a pretend model and are clearly marked "Simulated". |
| Safe saving | Files are written to a temporary file first and then swapped in, so a crash never leaves a half-written result. |
| Hypotheses first | Each experiment's plan was committed to Git before it ran. |

## Files to open

- `run.py`: one-command setup and start.
- `src/llm_reliability/api/app.py` and `api/routers/`: the API endpoints (experiments, runs,
  jobs, analytics, diagnostics, rag, robustness, health).
- `src/llm_reliability/experiments/`: experiment definitions, saving runs (`local_repository.py`),
  fingerprints (`fingerprint.py`), environment record (`environment.py`).
- API documentation, live: http://127.0.0.1:8000/api/v1/docs

## Numbers to remember

- 9 backend folders: datasets, providers, rag, evaluation, diagnostics, experiments, analytics,
  reliability, api.
- 571 backend tests pass (7 opt-in integration tests skipped); ruff and mypy clean.
- 22 experiments and 27 runs in the store.

## Questions you may get

1. **Why FastAPI?** Fast, simple, and it creates API documentation automatically. Pydantic
   checks every request, so bad data is rejected early with a clear error.
2. **Why a separate backend and frontend?** The backend can be used without the website (for
   example from scripts), and each side can be tested on its own.
3. **What happens if a model call fails?** The provider retries up to 3 times with growing waits
   (exponential backoff). If it still fails, the question is recorded as crashed, never as a pass.
4. **How do you know two runs are comparable?** Their fingerprints. The comparison screen warns
   when questions, checkers or settings differ.
5. **Can someone repeat your results?** Yes. The raw runs are archived; for EXP-001 we checked that
   restoring them on a clean copy reproduces `results.json`. A new model run on another computer may differ slightly,
   because model behaviour depends on hardware and versions.
6. **Why save everything instead of just the score?** A score alone cannot be checked. With the
   evidence you can see exactly why each answer passed or failed.
7. **What is a background job?** A run is started and the page checks its progress, instead of
   waiting for one long request that could time out.
