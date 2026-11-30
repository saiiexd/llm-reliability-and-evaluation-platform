/**
 * "Start here": the whole project on one page, in everyday words.
 *
 * Pick a run, see how many answers were right, then flip through the
 * questions one at a time. Verdicts and reasons are the same ones the
 * Results page shows (testCaseVerdict + backend failure category); only the
 * wording is simpler. The researcher screens stay one click away.
 */
import { useMemo, useState, type ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { DataStateView } from "../components/DataStateView";
import { FixtureNotice } from "../components/FixtureNotice";
import { ReplayNotice } from "../components/ReplayNotice";
import { SimulatedNotice } from "../components/SimulatedNotice";
import { useDiagnostics, useExperiments, useRun, useRuns } from "../data/useData";
import { isAbstention } from "../lib/abstention";
import { testCaseVerdict, verdictCounts, type Verdict } from "../lib/derived";
import {
  SIMPLE_VERDICT,
  SIMPLE_VERDICT_ORDER,
  compareGroups,
  defaultRunId,
  friendlyRunName,
  runGroup,
  simpleReason,
} from "../lib/simple";
import type { ExperimentDefinition, ExperimentRun } from "../types/domain";

// --- Small visual pieces ---------------------------------------------------

const VERDICT_STYLE: Record<Verdict, string> = {
  passed: "border-ink/70 bg-ink text-paper",
  disputed: "border-ink-soft/60 bg-paper-raised text-ink",
  failed: "border-accent bg-accent text-paper",
  unscored: "border-dashed border-ink-soft/60 bg-transparent text-ink-soft",
  error: "border-accent/60 bg-accent-soft text-accent",
};

function VerdictIcon({ verdict, className = "h-4 w-4" }: { verdict: Verdict; className?: string }) {
  const common = {
    className,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 3,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true,
  };
  switch (verdict) {
    case "passed":
      return (
        <svg {...common}>
          <path d="M5 12.5l4.5 4.5L19 7.5" />
        </svg>
      );
    case "failed":
      return (
        <svg {...common}>
          <path d="M6 6l12 12M18 6L6 18" />
        </svg>
      );
    case "disputed":
      return (
        <svg {...common}>
          <path d="M9 9a3 3 0 1 1 4 2.8c-.7.3-1 .9-1 1.7V14" />
          <path d="M12 18h.01" />
        </svg>
      );
    case "unscored":
      return (
        <svg {...common}>
          <path d="M7 12h10" />
        </svg>
      );
    default:
      return (
        <svg {...common}>
          <path d="M12 6v7M12 17.5h.01" />
        </svg>
      );
  }
}

function VerdictPill({ verdict, big = false }: { verdict: Verdict; big?: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-medium ${VERDICT_STYLE[verdict]} ${
        big ? "px-3.5 py-1.5 text-base" : "px-2.5 py-0.5 text-xs"
      }`}
    >
      <VerdictIcon verdict={verdict} className={big ? "h-4 w-4" : "h-3 w-3"} />
      {SIMPLE_VERDICT[verdict].label}
    </span>
  );
}

// --- Page --------------------------------------------------------------------

const STEPS = [
  { title: "Ask", text: "We ask the AI a question from the quiz." },
  {
    title: "Look it up",
    text: "The AI can read a few Wikipedia pages before it answers, like an open-book test.",
  },
  { title: "Check", text: "Different checkers mark the answer. If it is wrong, we find out why." },
];

const LEARNED = [
  {
    title: "Looking things up helps a lot",
    text: "With the right pages to read, the bigger AI got 58% of answers right instead of 13%.",
    source: "EXP-001 · AI checker · 60 questions",
  },
  {
    title: "Small wording changes matter",
    text: "Asking the same question in different words changed about 1 in 5 results.",
    source: "EXP-002 · 57 reworded questions",
  },
  {
    title: "Marking is hard too",
    text: "On the very same answers, a strict checker said 30% were right and an AI checker said 58%. That is why some answers show “Checkers disagree”.",
    source: "EXP-001 · 60 questions",
  },
];

export function StartHerePage() {
  const runsState = useRuns();
  const experimentsState = useExperiments();
  const [params, setParams] = useSearchParams();

  const runs = useMemo(() => runsState.data ?? [], [runsState.data]);
  const experiments = useMemo(() => {
    const map = new Map<string, ExperimentDefinition>();
    for (const e of experimentsState.data ?? []) map.set(e.experiment_id, e);
    return map;
  }, [experimentsState.data]);

  const selectedId = params.get("run") ?? defaultRunId(runs);

  return (
    <div className="space-y-14">
      <FixtureNotice />

      <section className="max-w-3xl">
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
          Can an AI answer quiz questions correctly?
        </h1>
        <p className="mt-4 text-lg leading-relaxed text-ink-soft">
          We give an AI (a computer program that writes answers) a quiz of questions we already know
          the answers to. Then we check every answer, and when one is wrong, we find out why.
        </p>
      </section>

      <section aria-label="How it works" className="grid gap-4 sm:grid-cols-3">
        {STEPS.map((s, i) => (
          <div key={s.title} className="rounded-xl border border-line bg-paper-dim p-5">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-ink text-sm font-semibold text-paper">
              {i + 1}
            </div>
            <h2 className="mt-3 text-lg font-semibold">{s.title}</h2>
            <p className="mt-1 text-ink-soft">{s.text}</p>
          </div>
        ))}
      </section>

      <section aria-labelledby="pick-run">
        <h2 id="pick-run" className="text-2xl font-semibold">
          Look at a quiz
        </h2>
        <p className="mt-1 text-ink-soft">Pick a quiz run. The first one is chosen for you.</p>
        <DataStateView loading={runsState.loading} error={runsState.error} onRetry={runsState.refetch}>
          {runs.length === 0 ? (
            <p className="mt-6 text-ink-soft">No runs yet. Run an experiment first.</p>
          ) : (
            <>
              <RunPicker
                runs={runs}
                experiments={experiments}
                value={selectedId ?? ""}
                onChange={(id) => setParams({ run: id }, { replace: true })}
              />
              {selectedId && (
                <RunQuiz
                  key={selectedId}
                  runId={selectedId}
                  experiment={experiments.get(
                    runs.find((r) => r.run_id === selectedId)?.experiment_id ?? "",
                  )}
                />
              )}
            </>
          )}
        </DataStateView>
      </section>

      <section aria-labelledby="learned">
        <h2 id="learned" className="text-2xl font-semibold">
          What we learned
        </h2>
        <p className="mt-1 text-ink-soft">From our real experiments with local AI models.</p>
        <div className="mt-5 grid gap-4 sm:grid-cols-3">
          {LEARNED.map((l) => (
            <div key={l.title} className="flex flex-col rounded-xl border border-line bg-paper-dim p-5">
              <h3 className="text-lg font-semibold">{l.title}</h3>
              <p className="mt-2 flex-1 text-ink-soft">{l.text}</p>
              <p className="mt-4 text-xs text-ink-soft/80">{l.source}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="flex flex-col items-start justify-between gap-4 rounded-xl border border-line p-6 sm:flex-row sm:items-center">
        <div>
          <h2 className="text-lg font-semibold">Want every number?</h2>
          <p className="mt-1 text-ink-soft">
            The researcher view has all runs, every checker, comparisons and charts.
          </p>
        </div>
        <Link
          to="/overview"
          className="shrink-0 rounded-md bg-ink px-4 py-2 text-sm font-medium text-paper hover:bg-ink/85"
        >
          Open the researcher view
        </Link>
      </section>
    </div>
  );
}

function RunPicker({
  runs,
  experiments,
  value,
  onChange,
}: {
  runs: ExperimentRun[];
  experiments: Map<string, ExperimentDefinition>;
  value: string;
  onChange: (runId: string) => void;
}) {
  const groups = useMemo(() => {
    // Repeats of one experiment get "try 2", "try 3" in start order.
    const sorted = [...runs].sort((a, b) => a.started_at.localeCompare(b.started_at));
    const seen = new Map<string, number>();
    const totals = new Map<string, number>();
    for (const r of sorted) totals.set(r.experiment_id, (totals.get(r.experiment_id) ?? 0) + 1);
    const byGroup = new Map<string, { id: string; label: string }[]>();
    for (const r of sorted) {
      const exp = experiments.get(r.experiment_id);
      const n = (seen.get(r.experiment_id) ?? 0) + 1;
      seen.set(r.experiment_id, n);
      let label = friendlyRunName(r, exp);
      if ((totals.get(r.experiment_id) ?? 0) > 1) label += ` (try ${n})`;
      const group = runGroup(r, exp?.name);
      byGroup.set(group, [...(byGroup.get(group) ?? []), { id: r.run_id, label }]);
    }
    return [...byGroup.entries()].sort(([a], [b]) => compareGroups(a, b));
  }, [runs, experiments]);

  return (
    <label className="mt-5 block max-w-xl">
      <span className="sr-only">Quiz run</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="w-full rounded-lg border border-line bg-paper-dim px-3 py-2.5 text-base text-ink"
      >
        {groups.map(([group, items]) => (
          <optgroup key={group} label={group}>
            {items.map((o) => (
              <option key={o.id} value={o.id}>
                {o.label}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
    </label>
  );
}

type Filter = "all" | Verdict;

function RunQuiz({ runId, experiment }: { runId: string; experiment?: ExperimentDefinition }) {
  const runState = useRun(runId);
  const diagState = useDiagnostics(runId);
  const [filter, setFilter] = useState<Filter>("all");
  const [index, setIndex] = useState(0);

  const run = runState.data;
  const results = useMemo(() => run?.result?.test_case_results ?? [], [run]);
  const verdicts = useMemo(() => results.map(testCaseVerdict), [results]);
  const counts = useMemo(() => verdictCounts(results), [results]);
  const visible = useMemo(
    () => results.map((_, i) => i).filter((i) => filter === "all" || verdicts[i] === filter),
    [results, verdicts, filter],
  );

  const current = visible.includes(index) ? index : (visible[0] ?? 0);
  const pos = visible.indexOf(current);
  const tc = results[current];
  const verdict = verdicts[current];
  const diag = tc ? diagState.data?.[tc.test_case_id] : undefined;
  const answer = tc?.model_response?.output_text ?? tc?.output_text ?? null;
  const abstentions = results.filter((r) =>
    isAbstention(r.model_response?.output_text ?? r.output_text),
  ).length;

  return (
    <DataStateView loading={runState.loading} error={runState.error} onRetry={runState.refetch}>
      {run && (
        <div className="mt-6 space-y-6">
          <SimulatedNotice run={run} />
          <ReplayNotice run={run} />

          {/* Score */}
          <div className="rounded-xl border border-line bg-paper-dim p-6">
            <p className="font-medium">{friendlyRunName(run, experiment)}</p>
            <p className="mt-0.5 text-xs text-ink-soft">{experiment?.name ?? run.experiment_id}</p>
            <p className="mt-2 text-4xl font-semibold tracking-tight sm:text-5xl">
              {counts.passed} <span className="text-2xl font-normal text-ink-soft">out of</span>{" "}
              {counts.total}
            </p>
            <p className="mt-1 text-lg">answers were marked right by every checker.</p>
            {abstentions > 0 && (
              <p className="mt-2 text-ink-soft">
                {abstentions === 1 ? "Once" : `${abstentions} times`}, the AI said “I don’t know”
                instead of guessing.
              </p>
            )}

            <ul className="mt-5 flex flex-wrap gap-2" aria-label="Show only">
              <li>
                <FilterButton active={filter === "all"} onClick={() => setFilter("all")}>
                  All {counts.total}
                </FilterButton>
              </li>
              {SIMPLE_VERDICT_ORDER.filter((v) => counts[v] > 0).map((v) => (
                <li key={v}>
                  <FilterButton active={filter === v} onClick={() => setFilter(v)}>
                    <VerdictIcon verdict={v} className="h-3.5 w-3.5" />
                    {SIMPLE_VERDICT[v].label} {counts[v]}
                  </FilterButton>
                </li>
              ))}
            </ul>

            {/* One square per question */}
            <div className="mt-5 flex flex-wrap gap-1.5" role="list" aria-label="Every question">
              {results.map((r, i) => {
                const v = verdicts[i];
                const dim = filter !== "all" && v !== filter;
                return (
                  <button
                    key={r.test_case_id}
                    type="button"
                    role="listitem"
                    onClick={() => {
                      if (dim) setFilter("all");
                      setIndex(i);
                    }}
                    title={`Question ${i + 1}: ${SIMPLE_VERDICT[v].label}`}
                    aria-label={`Question ${i + 1}: ${SIMPLE_VERDICT[v].label}`}
                    aria-current={i === current ? "true" : undefined}
                    className={`flex h-7 w-7 items-center justify-center rounded-md border transition ${VERDICT_STYLE[v]} ${
                      dim ? "opacity-20" : ""
                    } ${i === current ? "ring-2 ring-ink ring-offset-2 ring-offset-paper-dim" : ""}`}
                  >
                    <VerdictIcon verdict={v} className="h-3.5 w-3.5" />
                  </button>
                );
              })}
            </div>
            <p className="mt-3 text-xs text-ink-soft">Each square is one question. Click one to read it.</p>
          </div>

          {/* One question */}
          {tc && (
            <article className="rounded-xl border border-line p-6" aria-label="Question">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-sm text-ink-soft">
                  Question {current + 1} of {results.length}
                </p>
                <VerdictPill verdict={verdict} big />
              </div>
              <h3 className="mt-3 text-xl font-semibold leading-snug sm:text-2xl">{tc.input_text}</h3>

              <div className="mt-5 grid gap-3 sm:grid-cols-2">
                <div className="rounded-lg bg-paper-raised p-4">
                  <p className="text-sm text-ink-soft">The AI said</p>
                  <p className="mt-1 text-lg">{answer ?? "(no answer)"}</p>
                  {isAbstention(answer) && (
                    <p className="mt-2 text-sm text-ink-soft">
                      The AI said it does not know, instead of guessing.
                    </p>
                  )}
                </div>
                <div className="rounded-lg bg-paper-raised p-4">
                  <p className="text-sm text-ink-soft">The right answer</p>
                  <p className="mt-1 text-lg">{tc.reference_answer ?? "(not given)"}</p>
                </div>
              </div>

              <div className="mt-4 rounded-lg border border-line p-4">
                <p className="text-sm font-medium">Why?</p>
                <p className="mt-1 text-ink-soft">{simpleReason(diag?.failure_category, verdict)}</p>
              </div>

              <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={pos <= 0}
                    onClick={() => setIndex(visible[pos - 1])}
                    className="rounded-md border border-line px-4 py-2 text-sm disabled:opacity-40"
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    disabled={pos < 0 || pos >= visible.length - 1}
                    onClick={() => setIndex(visible[pos + 1])}
                    className="rounded-md bg-ink px-4 py-2 text-sm font-medium text-paper disabled:opacity-40"
                  >
                    Next question
                  </button>
                </div>
                <Link
                  to={`/runs/${run.run_id}/test-cases/${tc.test_case_id}`}
                  className="text-sm text-ink-soft underline underline-offset-4 hover:text-ink"
                >
                  See every checker's details
                </Link>
              </div>
            </article>
          )}
        </div>
      )}
    </DataStateView>
  );
}

function FilterButton({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-sm tabular-nums ${
        active ? "border-ink bg-ink text-paper" : "border-line text-ink hover:border-ink-soft"
      }`}
    >
      {children}
    </button>
  );
}
