# LLM Reliability & Evaluation Platform

**Measure whether a RAG system's answers can be trusted, and when one is wrong, find the stage that failed.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local%20models-000000)

![Run results: per-question verdicts, checker agreement and diagnosed failure causes](docs/submission/screenshots/05-run-results.png)

## Overview

Most LLM evaluation reports a single score. A single score hides the questions that matter when a
retrieval-augmented generation (RAG) system gets an answer wrong: was the right passage retrieved,
did the model misuse a correct passage, or is the grader itself unreliable?

This platform runs a question set with known answers through a RAG pipeline, grades every answer
with several independent evaluators, stores the full evidence for each answer, and attributes each
failure to a pipeline stage. It is built for controlled, reproducible experiments on local models.

- **End-to-end pipeline:** retrieve → generate → evaluate → diagnose, on local models served by Ollama.
- **Multiple independent evaluators:** exact match, SQuAD match, BERTScore, and LLM judges for
  correctness and faithfulness, with agreement between them measured (Cohen's κ).
- **Failure diagnosis:** each failing answer is assigned a cause (retrieval failure, generation
  failure, evaluator disagreement, unsupported or contradicted answer) with supporting evidence.
- **Reproducibility by construction:** experiment definitions are fingerprinted; runs record the
  full configuration, git commit and library versions; mismatched configurations are refused.
- **Research console:** a React interface for creating experiments, inspecting every answer, and
  comparing runs, failure causes, retrieval quality, consistency, latency and cost.

## Key results

Three pre-registered experiments (hypotheses committed to Git before each run) on 60 SQuAD v1.1
questions, with more than 540 real model generations on a laptop GPU (RTX 3050, 6 GB).

| Experiment | Research question | Result |
|---|---|---|
| [EXP-001](research/experiments/EXP-001_local_rag_reliability/) | How reliable are generation and retrieval? | Top-3 retrieval raised Qwen 3 4B from **13% to 58%** correct (LLM judge, McNemar p = 4.6e-7). Retrieval Hit@3 was **86.7%** (MRR 0.72). |
| [EXP-002](research/experiments/EXP-002_robustness/) | Is the system robust to small input changes? | Rewording a question changed **19.3%** of verdicts; reordering passages **5.0%**; noise floor **1.7%**. |
| [EXP-003](research/experiments/EXP-003_judge_rubric_v2/) | Can the LLM judge be trusted? | Re-grading produced 0 verdict changes. Rubric v2 correctly labelled all 8 abstentions as `no_claim`, but did not raise agreement with SQuAD EM in 3 of 4 sources. |

**Central finding:** the same set of answers scored **30%** (exact match), **43%** (SQuAD EM) or
**58%** (LLM judge). The choice of grader moves the headline number by almost 2×, so the grader
has to be evaluated as carefully as the model.

Full tables, confidence intervals, per-question data and archived runs are in
[`research/experiments/`](research/experiments/).

## Architecture

```mermaid
flowchart LR
    D[Dataset<br/>SQuAD v1.1 subset] --> R[Retriever<br/>nomic-embed-text, top-K]
    R --> G[Generator<br/>Qwen 3 4B / Gemma 3 1B]
    G --> E[Evaluators<br/>EM · SQuAD · BERTScore<br/>LLM judges]
    E --> X[Diagnosis<br/>failure taxonomy]
    X --> S[(Run store<br/>JSON + provenance)]
    S --> A[FastAPI<br/>/api/v1]
    A --> C[React console]
```

An **experiment definition** pins a dataset version, model configuration and evaluator
configurations under a SHA-256 fingerprint. It is executed through an allowlisted **adapter**
(mock, RAG pipeline, OpenAI-compatible, or replay); execution is refused if the evaluators, RAG
settings or prompt template differ from the definition. Each answer is scored by every evaluator
in isolation, and execution success is kept separate from evaluation verdicts. A run is persisted
as one JSON file with a configuration snapshot and provenance: adapter, executed model IDs,
simulated components, git commit, and Python and library versions. Retrieval metrics, diagnoses
and analytics are computed when results are read.

The full design, metric definitions and failure taxonomy are in the
[technical report](docs/PROJECT_TECHNICAL_UNDERSTANDING.md) (sections 4–9).

## Quick start

**Requirements:** Python 3.13+, Node.js 20+. Optional: [Ollama](https://ollama.com) for real models.

```bash
git clone https://github.com/saiiexd/llm-reliability-and-evaluation-platform.git
cd llm-reliability-and-evaluation-platform

# Optional: models for real (non-simulated) runs
ollama pull qwen3:4b-instruct && ollama pull nomic-embed-text

python run.py
```

Open **http://localhost:5173**. Interactive API docs are at **http://127.0.0.1:8000/api/v1/docs**.

`run.py` creates the virtual environment, installs backend and frontend dependencies, seeds the
demo experiments, points the backend at Ollama if it is running, and starts both servers. The
first run takes one to two minutes; later runs start in seconds. Use `python run.py --setup` to
install without starting anything.

<details>
<summary>Setup details and configuration</summary>

| Step | Runs when |
|---|---|
| Create `.venv` (uv if installed, otherwise `python -m venv`) | `.venv` does not exist |
| Install the backend: `-e ".[dev]"` | the package is not importable from `.venv` |
| Install the console: `npm ci` in `frontend/` | `frontend/node_modules` is missing |
| Seed the simulated demo experiments | the store has no demo runs; existing runs are never changed |
| Point the backend at Ollama (`http://localhost:11434/v1`) | Ollama is running and no model server is configured |
| Start the API on :8000 and the console on :5173 | always, unless `--setup` is passed |

- Ports 8000 and 5173 must be free. The console port is fixed because the API only accepts
  requests from it (CORS).
- Configuration comes from environment variables or `.env` with the prefix `LLM_RELIABILITY_`.
  For example, `LLM_RELIABILITY_PERSISTENCE_DIR` moves the experiment store and
  `LLM_RELIABILITY_OPENAI_BASE_URL` selects a model server other than Ollama.
- After changing `pyproject.toml` or `frontend/package-lock.json`, reinstall manually:
  `uv pip install -e ".[dev]"` or `cd frontend && npm ci`.
- Tested on Linux. Not tested on Windows or macOS.

</details>

## Using the console

| Page | Purpose |
|---|---|
| **Start here** | A plain-language walkthrough of one run: overall score, one tile per question, and a one-sentence reason for each verdict |
| **Overview** | Overall pass rate, latest run, recent runs |
| **Experiments** | Create an experiment (questions, retrieval, model, evaluators) and run it as a background job |
| **Results** | One run in detail: expected vs actual answer, every evaluator's verdict and reasoning, the diagnosis, retrieved passages |
| **Analysis** | Compare runs, failure causes, retrieval metrics, repeat consistency, latency and token cost |

The **Live API / Demo data** switch selects real data or bundled sample data. Demo runs use a mock
model and are labelled **Simulated** throughout the interface.

<details>
<summary>Running a new experiment on a real model</summary>

1. Pull the models and start `python run.py`. The ready banner should report `Real models: Ollama found`.
2. **Experiments → New experiment.** Choose *SQuAD v1.1 subset*, a retrieval setting (closed
   book or top-K), the served model name (for example `qwen3:4b-instruct`), and evaluators. LLM
   judges also need a judge model and a rubric version (v1 or v2).
3. Open the experiment, choose an adapter under **Run it**, confirm that requests will be sent to
   a model server, and press **Run**. Progress is shown while the job runs.
4. Inspect the run in **Results**. Its reproducibility record shows the git commit and library
   versions it ran with.
5. Use **Compare models / repeat** for repeat-consistency studies and **Analysis → Compare runs**
   to compare configurations. The console warns when two runs are not comparable.

The same flow is available over the API: `POST /experiments`, then `POST /experiments/{id}/jobs`,
then poll `GET /jobs/{job_id}`.

</details>

## Evaluation methodology

### Evaluators and metrics

| Evaluator / metric | Measures | Notes |
|---|---|---|
| `exact_match` | Output equals the reference after case and whitespace normalisation | Strict; rejects valid paraphrases |
| `squad_match` | SQuAD-normalised match against any gold answer; score is token F1 | Lexical |
| `semantic_similarity` | BERTScore F1 above a threshold | Real BERTScore via the optional `.[semantic]` extra; the API default is a labelled simulated backend |
| `llm_judge` | Correctness against the reference, graded by an LLM with a rubric | Rubric v1, or v2 (considers all accepted answers) |
| `llm_faithfulness_judge` | Whether the answer is supported by the retrieved context | v2 adds `no_claim` for abstentions |
| Hit@K, Recall@K, Precision@K, MRR | Retrieval quality against labelled relevant chunks | Computed at the run's own K |
| Repeat consistency | Output and verdict stability across repeated runs of one configuration | `/analytics/consistency` |

Statistics: Wilson 95% confidence intervals for proportions, exact McNemar tests for paired
comparisons, and Cohen's κ for agreement between evaluators.

### Failure taxonomy

Each non-passing answer receives one diagnosis, attributed to the earliest failing stage:

| Category | Meaning |
|---|---|
| `retrieval_failure` | The retriever did not return a passage containing the answer |
| `generation_failure` | The correct passage was retrieved but the model still answered wrongly |
| `unsupported` / `contradicted` | The answer is not supported by, or contradicts, the retrieved passages |
| `incorrect` | The answer is wrong, and no retrieval evidence is available to attribute the cause further |
| `evaluator_disagreement` | Independent evaluators of the same criterion reached conflicting verdicts |
| `insufficient_evidence` / `undetermined` | No relevant evidence exists, or the evidence does not clearly support any category |

Robustness studies pair a baseline with a controlled perturbation (question rewording, context
reordering, top-K change, irrelevant-context injection, prompt-template change) and report the
verdict-flip rate against a repeat-run noise floor.

## API

All endpoints are under `/api/v1`. Interactive documentation is served at `/api/v1/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/providers` | Service status; model-provider readiness (no secrets returned) |
| GET, POST | `/experiments` | List or create experiment definitions |
| GET | `/experiments/{id}`, `/experiments/{id}/runs` | A definition and its runs |
| POST | `/experiments/{id}/execute` | Run synchronously with an allowlisted adapter |
| POST / GET | `/experiments/{id}/jobs`, `/jobs`, `/jobs/{job_id}` | Run in the background and track progress |
| GET | `/datasets` | Bundled dataset presets |
| POST / GET | `/benchmarks/execute`, `/benchmarks/{id}/runs` | Several adapters × repetitions |
| GET | `/runs`, `/runs/{id}`, `/runs/{id}/test-cases[/{tc}]`, `/runs/{id}/summaries` | Runs, per-question results, summaries |
| GET | `/diagnostics[/{run}/{tc}]` | Failure diagnoses with evidence |
| GET | `/rag/retrieval-results[/{run}/{tc}]` | Retrieved passages and retrieval metrics |
| GET | `/robustness[/{run}]` | Baseline/perturbation comparisons |
| GET | `/analytics/{overview, evaluators, failures, retrieval, robustness, performance, comparisons, consistency}`, `/analytics/trends/{experiment}` | Aggregates, evaluator agreement, comparisons, consistency |

## Reproducing the studies

The pre-registered studies are scripts that run against local Ollama models:

```bash
ollama pull qwen3:4b-instruct && ollama pull gemma3:1b && ollama pull nomic-embed-text

.venv/bin/python scripts/run_reliability_study.py       # EXP-001, about 25 min on an RTX 3050 6 GB
.venv/bin/python scripts/analyze_reliability_study.py   # writes results.json, results_tables.md, per_case.csv
```

To inspect the archived EXP-001 runs without re-running them:

```bash
tar xzf research/experiments/EXP-001_local_rag_reliability/runs.tar.gz -C experiments
```

EXP-003 (judge re-grading) is run with `scripts/run_rejudge_study.py`. Each experiment folder
contains its `definition.md` (written before the run), `results.md`, generated tables,
per-question CSV and archived runs.

## Development

```bash
.venv/bin/pytest                                              # backend tests
.venv/bin/ruff check src tests scripts run.py && .venv/bin/mypy
cd frontend && npm test && npm run lint && npm run build      # frontend tests, lint, production build
```

- Run the servers separately with
  `.venv/bin/python -m uvicorn llm_reliability.api.app:app --port 8000` and
  `cd frontend && npm run dev`.
- Tests never touch `./experiments`; each API test uses a temporary store.
- Optional real BERTScore and SentenceTransformer embeddings (CPU):

  ```bash
  uv pip install torch --index-url https://download.pytorch.org/whl/cpu
  uv pip install -e ".[semantic,embeddings]"
  LLM_RELIABILITY_RUN_INTEGRATION_TESTS=1 pytest \
    tests/evaluation/test_semantic_similarity_integration.py tests/rag/test_embeddings_integration.py
  ```

**Status (verified 2026-12-03):** 576 backend tests pass (7 opt-in integration tests skipped),
83 frontend tests pass, ruff and mypy are clean, the production build succeeds, and
`python run.py` starts both servers.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for engineering conventions.

## Project structure

```
src/llm_reliability/
  evaluation/    domain models, EvaluationRunner, evaluators, adapters, prompting, replay
  datasets/      loaders for bundled datasets (SQuAD subset, frozen paraphrases)
  rag/           chunking, embeddings, retriever, RagPipeline, retrieval metrics, faithfulness judge
  experiments/   definitions, runs, fingerprints, ExperimentManager, JSON repository
  providers/     OpenAI and OpenAI-compatible adapters with retries and token accounting
  diagnostics/   failure taxonomy, diagnosis rules, sentence-level evidence, robustness pairs
  reliability/   per-evaluator summaries and reliability findings
  analytics/     aggregation, run comparison, agreement (κ), consistency, annotation, statistics
  api/           FastAPI app, routers, schemas, allowlisted registries, background jobs
frontend/        React + TypeScript research console
tests/           backend test suite (pytest)
scripts/         demo seeding, fixture export, dataset builders, study runners and analyses
data/            small versioned datasets
experiments/     experiment store (definitions versioned; runs/ is git-ignored)
research/        project definition, design notes, experiments EXP-001..003, annotation kit
docs/            technical report and submission material
```

## Limitations

- **Sample size.** Each study uses 60 questions, so small differences between configurations
  (for example top-1 vs top-3, Qwen vs Gemma) cannot be separated from noise.
- **Judge not yet validated against humans.** LLM-judge verdicts have been checked for
  consistency and against lexical metrics, not against human grading. A 238-answer annotation
  kit is prepared in [`research/annotation/`](research/annotation/); labelling it is the next step.
- **Judge self-preference.** The judge model (Qwen 3 4B) also generated some of the answers it
  grades, which may bias comparisons between models.
- **Dataset.** SQuAD questions were written against a single paragraph, so closed-book scores
  are a floor rather than a fair measure of model knowledge.
- **Scope.** Hosted OpenAI adapters are implemented but were not tested with a real key. Only
  Linux has been tested.

## Tech stack

**Backend:** Python 3.13, FastAPI, Pydantic, `openai` client, Ollama (Qwen 3 4B, Gemma 3 1B,
nomic-embed-text) · **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Recharts ·
**Quality:** pytest, Vitest, ruff, mypy. Runs entirely on a laptop GPU with no paid API.

## Documentation

| Document | Contents |
|---|---|
| [Technical report](docs/PROJECT_TECHNICAL_UNDERSTANDING.md) ([PDF](docs/PROJECT_TECHNICAL_UNDERSTANDING.pdf)) | Architecture, metrics, failure taxonomy, experiments, risks, roadmap |
| [`research/experiments/`](research/experiments/) | Experiment plans, results, per-question data and archived runs |
| [`frontend/README.md`](frontend/README.md) | Console concepts and frontend code structure |
| [Project guide](docs/submission/Project_Guide.pdf) · [One-page summary](docs/submission/Project_One_Page_Summary.pdf) | Non-technical explanations |
| [`docs/submission/`](docs/submission/) | Capstone submission: presentation, guides, diagrams, screenshots |
| [`docs/team/`](docs/team/) · [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) | Team parts and individual contributions |

## Data and security

- SQuAD-derived data is licensed CC BY-SA 4.0 (Rajpurkar et al., 2016).
- Experiment definitions that contain credential-like keys (`api_key`, `token`, `password`, …)
  are rejected; secrets belong in server environment variables.
- `experiments/runs/` is git-ignored. Findings are recorded in `research/experiments/`.
