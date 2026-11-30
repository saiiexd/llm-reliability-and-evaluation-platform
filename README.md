# LLM Reliability & Evaluation Platform

A research platform for measuring **how and why LLM and RAG applications fail**. It runs a
versioned set of questions through a model or RAG pipeline, scores every answer with several
independent evaluators, keeps all the evidence (prompt, retrieved passages, output, each
evaluator's verdict and reasoning, configuration, provenance), attributes failures to a pipeline
stage, and compares runs only when the comparison is valid.

It is not a chatbot. The pipeline it studies is:

```
Question -> Retrieval -> Retrieved context -> Generation -> Answer -> Evaluation -> Diagnosis
```

## Documentation

| Document | What it is |
|---|---|
| [`docs/PROJECT_TECHNICAL_UNDERSTANDING.md`](docs/PROJECT_TECHNICAL_UNDERSTANDING.md) ([PDF](docs/PROJECT_TECHNICAL_UNDERSTANDING.pdf)) | Full technical report: research foundations, architecture and lifecycle diagrams, metric definitions, failure taxonomy, experimental design, data model, implementation audit, related work, risks, roadmap |
| [`research/experiments/EXP-001_local_rag_reliability/`](research/experiments/EXP-001_local_rag_reliability/) | Model and retrieval reliability (RQ1, RQ2, RQ4, RQ7): definition (written before running), results, failure analysis, per-case data, archived runs |
| [`research/experiments/EXP-002_robustness/`](research/experiments/EXP-002_robustness/) | Robustness to controlled perturbations (RQ5): reworded questions, passage order, off-topic passage, answer template |
| [`research/experiments/EXP-003_judge_rubric_v2/`](research/experiments/EXP-003_judge_rubric_v2/) | Evaluator reliability (RQ3): judge noise on identical answers and the effect of judge rubric v2 |
| [`research/annotation/`](research/annotation/) | Human-annotation kit (guideline, 238-row sheet, agreement tooling). No labels collected yet |
| [`docs/submission/`](docs/submission/) | University submission: presentation, one-page summary, project guide (simple explanation for the team), meeting script, figures and console screenshots. The PDFs are rendered from the HTML in `pdf-source/` with a Chromium browser (`--headless --print-to-pdf`) |
| [`frontend/README.md`](frontend/README.md) | Console concepts, 5-minute tour, frontend code structure |
| [`research/project_definition.md`](research/project_definition.md), [`research/notes/`](research/notes/) | Project definition and design notes per component |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Engineering rules |

## Status (verified 2026-11-30)

- Backend: 571 tests passed, 7 skipped (opt-in integration tests); ruff and mypy clean.
- Frontend: 78 tests passed; ESLint clean; production build succeeds.
- `python run.py` re-run on 2026-11-30: both servers start, API healthy, Ollama detected.
- `python run.py` verified on Linux (CachyOS) from a fresh clone, with uv and with the pip
  fallback: setup, demo data, both servers, busy-port detection, and clean shutdown (Ctrl+C and
  SIGTERM). Real Ollama runs through the API: closed book, and top-3 retrieval with both LLM judges
  (rubric v2). **Not tested on Windows or macOS.**
- Real local models (Ollama) verified end to end; EXP-001 ran 540 real generations. EXP-001,
  EXP-002 and EXP-003 are complete. Human labels are not collected yet (see `research/annotation/`).
- The demo experiments that ship with the repository use a mock model, fake embeddings and a
  canned judge. They exercise the platform and are marked **Simulated** in the console; do not
  read their numbers as model behaviour.

## Quick start

Prerequisites: Python 3.13+ (3.14 works) and Node.js 20+ with npm.
Recommended: [uv](https://docs.astral.sh/uv/) for a faster install.
Optional: [Ollama](https://ollama.com) for real local models.

```bash
git clone https://github.com/saiiexd/llm-reliability-and-evaluation-platform.git
cd llm-reliability-and-evaluation-platform
python run.py
```

Open **http://localhost:5173**. Press **Ctrl+C** to stop everything.

`python run.py` sets up whatever is missing, then starts the backend and the console. The first
run takes one to two minutes; later runs start in seconds.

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

### Development commands

```bash
.venv/bin/pytest                                      # 571 passed, 7 skipped
.venv/bin/ruff check src tests scripts run.py && .venv/bin/mypy
cd frontend && npm test && npm run lint && npm run build
```

- Run the servers separately: `.venv/bin/python -m uvicorn llm_reliability.api.app:app --port 8000`
  and `cd frontend && npm run dev`.
- Tests never touch `./experiments`; each API test uses a temporary store.

## Using the application

### The screens

The menu at the top starts with **Start here**, then four researcher screens. The switch at the top right chooses where data comes from:
**Live API** (the backend) or **Demo data** (sample data bundled with the console, with a notice
on every page). If the backend is down in Live mode, the console says so; it never switches to
demo data on its own.

| Screen | What it answers |
|---|---|
| **Start here** (home page) | The project in everyday words: pick a run, see how many answers were right, flip through the questions one at a time with a one-line reason for each |
| **Overview** | How are things going? Overall pass rate, the latest run, recent runs |
| **Experiments** | What was tested, and with what setup? Create experiments and run them |
| **Results** | How did one run go? Each question with its expected and actual answer, every check's verdict and reasoning, the diagnosis, and the retrieved passages |
| **Analysis** | Questions across runs, one per tab: **Compare runs**, **Why answers fail**, **Retrieval**, **Consistency**, **Speed & cost** |

### Tour 1: the demo data (2 minutes, no model needed)

1. Open **Overview** and click the latest run.
2. In **Results**, read the summary sentence, then filter the questions by verdict. Click a
   question to see what each check said and why the diagnosis blamed retrieval or generation.
3. Open **Analysis → Why answers fail** to see every failure ranked by cause, and
   **Analysis → Compare runs** to compare the top-1 and top-2 retrieval demos.

These runs are labelled **Simulated**: they show how the platform works, not how a model behaves.

### Tour 2: a real local model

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

## How it works (one paragraph)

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
frontend/        React + TypeScript console (Overview, Experiments, Results, Analysis)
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
