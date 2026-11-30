# LLM Reliability & Evaluation Platform

**A test lab that checks whether an AI's answers can be trusted, and when an answer is wrong,
finds out why.**

It asks an AI model questions whose answers we already know, grades every answer with several
independent checkers, keeps all the evidence, and names the step that failed.

## The idea in one story

Think of an open-book exam. The student (the **AI model**) gets a question, looks up pages in a
book (**retrieval**), then writes an answer (**generation**). A good teacher does not just mark
it wrong. They ask:

- Did the student open the **wrong page**? (a search problem)
- Did the student read the **right page** and still write a bad answer? (a writing problem)
- Is my **own marking** fair? (a grading problem)

This project is that teacher, built as software, for AI systems that answer questions from
documents (called **RAG**, Retrieval Augmented Generation).

## How it works

```
Question -> Retrieve -> Generate -> Evaluate -> Diagnose
```

| Step | What happens |
|---|---|
| 1. Questions | 60 questions from SQuAD v1.1 (Stanford questions about Wikipedia paragraphs, with known answers) |
| 2. Retrieve | Search 378 text chunks with embeddings (`nomic-embed-text`) and take the top 1 or top 3 |
| 3. Generate | A local AI model (Qwen 3 4B or Gemma 3 1B, run with Ollama) writes the answer from those passages |
| 4. Evaluate | Several checkers grade it: exact match, SQuAD match, an AI judge for correctness, an AI judge for faithfulness |
| 5. Diagnose | Rules name the failing step: retrieval failure, generation failure, checkers disagree, and others |

Everything is saved: prompt, passages, answer, every checker's verdict and reason, settings,
time and tokens. Any result can be inspected and the run repeated.

## What we found

Three experiments on real local models, more than 540 real AI answers. Each experiment's plan
was committed to Git before it ran.

| Experiment | Question | Main result |
|---|---|---|
| [EXP-001](research/experiments/EXP-001_local_rag_reliability/) | How reliable are the model and the search? | Looking things up raised correct answers from **13% to 58%** (Qwen 4B, AI judge). The search found the right chunk in its top 3 for **87%** of questions |
| [EXP-002](research/experiments/EXP-002_robustness/) | Does it break under small changes? | Rewording a question changed **19%** of results; reordering passages only **5%** (noise level 1.7%) |
| [EXP-003](research/experiments/EXP-003_judge_rubric_v2/) | Can we trust the AI judge? | The judge was consistent (0 changes on a re-grade). Rubric v2 fixed "I don't know" being marked "supported", but did not improve agreement with SQuAD scoring |

**Main lesson:** the same answers scored **30%** (exact match), **43%** (SQuAD match) or **58%**
(AI judge). How you grade decides the number, so the grader must be checked too.

**Limits:** only 60 questions, so small differences cannot be proven. The AI judge has not yet
been compared with human grading; the 238-answer labelling kit in
[`research/annotation/`](research/annotation/) is ready, and that is the next step.

## Run it

You need Python 3.13+ and Node.js 20+. Optional: [Ollama](https://ollama.com) for real models
(`ollama pull qwen3:4b-instruct && ollama pull nomic-embed-text`).

```bash
git clone https://github.com/saiiexd/llm-reliability-and-evaluation-platform.git
cd llm-reliability-and-evaluation-platform
python run.py
```

Open **http://localhost:5173**. Press **Ctrl+C** to stop. The first run sets everything up in one
to two minutes; later runs start in seconds. Ports 8000 (API) and 5173 (console) must be free.

<details>
<summary>What <code>python run.py</code> does</summary>

| Step | When it runs |
|---|---|
| Create `.venv` (uv if installed, otherwise `python -m venv`) | `.venv` does not exist |
| Install the backend: `-e ".[dev]"` | the package is not importable from `.venv` |
| Install the console: `npm ci` in `frontend/` | `frontend/node_modules` is missing |
| Seed the simulated demo experiments | the store has no demo runs. Existing runs are never changed |
| Point the backend at Ollama (`http://localhost:11434/v1`) | Ollama is running and no model server is configured |
| Start the API on :8000 and the console on :5173, wait until the API is healthy | always (skipped with `--setup`) |

| Command | What it does |
|---|---|
| `python run.py` | Set up if needed, then start both servers |
| `python run.py --setup` | Set up only; start nothing |

- When it is ready it prints the console URL, the API docs URL
  (http://127.0.0.1:8000/api/v1/docs) and whether real models are available.
- Ports 8000 and 5173 must be free. The console port is fixed because the API only accepts
  requests from it (CORS); if a port is busy, the command stops and says which one.
- After changing `pyproject.toml` or `frontend/package-lock.json`, reinstall by hand:
  `uv pip install -e ".[dev]"` or `cd frontend && npm ci`.
- Settings come from environment variables or `.env` (prefix `LLM_RELIABILITY_`). For example,
  `LLM_RELIABILITY_PERSISTENCE_DIR` moves the experiment store, and
  `LLM_RELIABILITY_OPENAI_BASE_URL` uses a model server other than Ollama.

- `python run.py --setup` sets up only and starts nothing.
- Settings come from environment variables or `.env` (prefix `LLM_RELIABILITY_`).
- Tested on Linux (CachyOS). **Not tested on Windows or macOS.**

</details>

## Use it

The **Start here** page opens first and explains a run in everyday words:

1. Under **Look at a quiz**, a real run is already chosen. Use the dropdown to pick another
   (for example "answers from memory" vs "looks up 3 pages first").
2. The big number is how many answers every checker marked right. Each square is one question:
   tick = right, cross = wrong, question mark = the checkers disagree.
3. Click a square or **Next question** to see the question, what the AI said, the right answer,
   and **Why?** in one sentence.
4. **Open the researcher view** for everything else:

| Screen | What it shows |
|---|---|
| **Overview** | Overall pass rate, the latest run, recent runs |
| **Experiments** | Create an experiment (questions, search, model, checkers) and run it |
| **Results** | One run in detail: each question, expected and actual answer, every checker's verdict and reason, the diagnosis, the passages |
| **Analysis** | Tabs: **Compare runs**, **Why answers fail**, **Retrieval**, **Consistency**, **Speed & cost** |

The switch at the top right chooses **Live API** (real data) or **Demo data** (sample data with a
warning on every page). Demo runs are marked **Simulated**: they test the platform, not a model.

<details>
<summary>Run a new experiment with a real model</summary>


1. Pull the models once: `ollama pull qwen3:4b-instruct && ollama pull nomic-embed-text`. Then
   start `python run.py`. The ready banner should say `Real models: Ollama found`.
2. **Experiments → New experiment.**
   - **Name** and **ID (used in the URL)**.
   - **Questions:** *SQuAD v1.1 subset · 60 questions*. Set **Use the first N questions** to 5
     for a first try.
   - **Retrieval:** *None (closed book)*, or *Top K* passages retrieved from the SQuAD paragraphs.
   - **Model:** set **Served model name** to `qwen3:4b-instruct`.
   - **Checks:** for example *SQuAD match* and *Correctness (LLM judge)*. LLM judges need a
     **Judge model** (for example `qwen3:4b-instruct`) and a **Judge rubric** (v1 or v2).
   - **Save experiment.**
3. Open the experiment. Under **Run it**, choose **One model**, pick
   *Local / OpenAI-compatible model, no retrieval* (closed book) or
   *Local / OpenAI-compatible model + SQuAD passage retrieval* (top K), tick
   **This sends requests to a model server**, and press **Run**. Progress is shown while it runs.
   The box mentions `LLM_RELIABILITY_OPENAI_BASE_URL`; `run.py` has already set it for Ollama.
4. Open the new run in **Results**. It is not labelled Simulated, and its reproducibility record
   shows the git commit and library versions it ran with.
5. To test stability, choose **Compare models / repeat** and set **Repeat each model** to 2 or
   more; then read **Analysis → Consistency**. To compare setups, use **Analysis → Compare runs**.
   The console warns when two runs are not comparable (different questions, checks or settings).

The same flow is available over the API: `POST /experiments` with `dataset_preset`,
`retrieval_top_k`, `judge_model_id` and `judge_rubric_version`, then `POST /experiments/{id}/jobs`
and poll `GET /jobs/{job_id}`. The API docs at `/api/v1/docs` let you try each call.

</details>

## Status (verified 2026-11-30)

- Backend: 576 tests pass (7 opt-in integration tests skipped); ruff and mypy clean.
- Frontend: 83 tests pass; ESLint clean; production build succeeds.
- `python run.py` starts both servers; real Ollama runs verified end to end.

## Built with

Python 3.13, FastAPI, Pydantic, Ollama (Qwen 3 4B, Gemma 3 1B, nomic-embed-text), the `openai`
client library, React 19 + TypeScript, Vite, Tailwind CSS, Recharts, pytest, Vitest, ruff, mypy.
Runs on a laptop GPU (RTX 3050, 6 GB) with no paid API.

## Documentation

| Read this | If you want |
|---|---|
| [`docs/team/`](docs/team/) | The project split into 6 parts, with a simple study guide per team member |
| [`docs/submission/Project_Guide.pdf`](docs/submission/Project_Guide.pdf) | Everything explained in simple words (9 pages) |
| [`docs/submission/Project_One_Page_Summary.pdf`](docs/submission/Project_One_Page_Summary.pdf) | The one-page summary |
| [`docs/PROJECT_TECHNICAL_UNDERSTANDING.md`](docs/PROJECT_TECHNICAL_UNDERSTANDING.md) ([PDF](docs/PROJECT_TECHNICAL_UNDERSTANDING.pdf)) | The full technical report: architecture, metrics, failure taxonomy, experiments, risks, roadmap |
| [`research/experiments/`](research/experiments/) | Each experiment's plan (written before running), results, per-question data and archived runs |
| [`frontend/README.md`](frontend/README.md) | Console concepts and frontend code structure |
| [`docs/submission/`](docs/submission/) | University submission: presentation, PDFs, figures and screenshots. The PDFs are rendered from the HTML in `pdf-source/` with a Chromium browser (`--headless --print-to-pdf`) |
| [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) | What each team member worked on, in their own words |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Engineering rules |

---

# Technical reference

## Development commands

```bash
.venv/bin/pytest                                      # 571 passed, 7 skipped
.venv/bin/ruff check src tests scripts run.py && .venv/bin/mypy
cd frontend && npm test && npm run lint && npm run build
```

- Run the servers separately: `.venv/bin/python -m uvicorn llm_reliability.api.app:app --port 8000`
  and `cd frontend && npm run dev`.
- Tests never touch `./experiments`; each API test uses a temporary store.

## Research studies (scripts)

The pre-registered studies are scripts, not console actions:

```bash
ollama pull qwen3:4b-instruct && ollama pull gemma3:1b && ollama pull nomic-embed-text
.venv/bin/python scripts/run_reliability_study.py        # EXP-001 (~25 min on an RTX 3050 6 GB)
.venv/bin/python scripts/analyze_reliability_study.py    # results.json, results_tables.md, per_case.csv
```

To see the archived EXP-001 runs without re-running:
`tar xzf research/experiments/EXP-001_local_rag_reliability/runs.tar.gz -C experiments`.

Hosted OpenAI adapters need `OPENAI_API_KEY` in the server environment (not tested: no key was
used).

Optional real BERTScore and SentenceTransformer embeddings, CPU only:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[semantic,embeddings]"
LLM_RELIABILITY_RUN_INTEGRATION_TESTS=1 pytest tests/evaluation/test_semantic_similarity_integration.py tests/rag/test_embeddings_integration.py
```

## Architecture in one paragraph

An **experiment definition** pins a dataset version, model configuration and evaluator
configurations under a SHA-256 fingerprint. **Executing** it through an allowlisted **adapter**
(mock, RAG pipeline, OpenAI or OpenAI-compatible, replay) is refused if the evaluators, RAG
settings or prompt template differ from the definition. Each test case is generated, then scored by every evaluator in
isolation; execution success and evaluation verdicts are kept separate. A run is persisted as one
JSON file with a full configuration snapshot and provenance (`adapter_id`,
`executed_model_ids`, `simulated_components`, and an `environment` record: git commit, Python and
library versions). Retrieval metrics, diagnoses and analytics are
computed when results are read. Details and diagrams: the technical report, sections 4–9.

## Evaluators and metrics

| Name | Measures | Notes |
|---|---|---|
| `exact_match` | Text equals the reference (case/whitespace normalized) | Strict; rejects paraphrases |
| `squad_match` | SQuAD-normalized match against any gold answer; score = token F1 | Lexical |
| `semantic_similarity` | BERTScore F1 ≥ threshold | The API registry uses a fake backend (labelled simulated). Real BERTScore (`.[semantic]`) is verified by opt-in integration tests |
| `llm_judge` | Correctness vs reference by an LLM rubric | Real judge when `judge_model_id` is set. Rubric v1, or v2 (all accepted answers) |
| `llm_faithfulness_judge` | Support by retrieved context | Real judge when `judge_model_id` is set; otherwise a canned demo judge (labelled simulated). v2 adds `no_claim` for abstentions |
| Hit@K, Recall@K, Precision@K, MRR | Retrieval vs `relevant_chunk_ids` | Computed automatically for RAG runs at the run's own K |
| Repeat consistency | Identical outputs and stable verdicts across repeats of one configuration and adapter | `/analytics/consistency`; Analysis → Reliability |

## API (all under `/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/providers` | Service status; provider readiness (no secrets) |
| GET, POST | `/experiments` | List / create experiment definitions |
| GET | `/experiments/{id}`, `/experiments/{id}/runs` | Definition; its runs |
| POST | `/experiments/{id}/execute` | Run once with an allowlisted adapter (waits for the result) |
| POST | `/experiments/{id}/jobs`; GET `/jobs`, `/jobs/{job_id}` | Run in the background, with progress |
| GET | `/datasets` | Bundled dataset presets (SQuAD v1.1 subset) |
| POST | `/benchmarks/execute`; GET `/benchmarks/{id}/runs` | Several adapters × repetitions |
| GET | `/runs`, `/runs/{id}`, `/runs/{id}/test-cases[/{tc}]`, `/runs/{id}/summaries` | Runs, per-question results, summaries |
| GET | `/diagnostics[/{run}/{tc}]` | Failure diagnoses with evidence |
| GET | `/rag/retrieval-results[/{run}/{tc}]` | Retrieved passages and retrieval metrics |
| GET | `/robustness[/{run}]` | Baseline/perturbation comparisons |
| GET | `/analytics/overview`, `/evaluators`, `/failures`, `/retrieval`, `/robustness`, `/performance`, `/comparisons`, `/consistency`, `/trends/{experiment}` | Aggregates, agreement (Cohen's κ), comparisons, repeat consistency |

## Repository layout

```
src/llm_reliability/
  evaluation/    domain models, EvaluationRunner, evaluators, adapters, closed-book prompting, replay
  datasets/      loaders for bundled benchmark datasets (SQuAD subset, frozen paraphrases)
  rag/           chunking, embeddings, retriever, RagPipeline, retrieval evaluators, faithfulness judge
  experiments/   definitions, runs, fingerprints, ExperimentManager, JSON repository
  providers/     OpenAI / OpenAI-compatible adapters with retries and token provenance
  diagnostics/   failure taxonomy, diagnosis rules, sentence evidence, robustness pairs
  reliability/   per-evaluator summaries, reliability findings
  analytics/     aggregations, comparison + compatibility, agreement (kappa), repeat consistency,
                 human-annotation export and agreement, proportions (Wilson, McNemar)
  api/           FastAPI app, routers, schemas, allowlisted registries, live models, jobs
frontend/        React + TypeScript console (Start here, Overview, Experiments, Results, Analysis)
tests/           backend tests (pytest)
scripts/         demo seeding, fixture export, examples, dataset builders, study runners + analyses
data/            small versioned datasets (SQuAD v1.1 subset, methodology eval set)
experiments/     experiment store: definitions are versioned; runs/ is git-ignored
research/        project definition, design notes, experiments (EXP-001..003), annotation kit
docs/            technical report (Markdown + PDF)
```

## Data and secrets

- Experiment definitions are written to disk; requests containing credential-like keys
  (`api_key`, `secret_key`, `token`, `password`, ...) are rejected. Keys belong in server
  environment variables.
- `experiments/runs/` is git-ignored. Findings belong in `research/experiments/` as documents;
  EXP-001's raw runs are archived there as `runs.tar.gz`.
- SQuAD-derived data is CC BY-SA 4.0 (Rajpurkar et al., 2016).
