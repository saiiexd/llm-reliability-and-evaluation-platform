/**
 * Plain-language helpers for the "Start here" page.
 *
 * Everything here translates existing data into everyday words. It does not
 * change any verdict: the five outcomes come from `testCaseVerdict` and the
 * reasons from the backend's failure category.
 */
import type { ExperimentRun, FailureCategory } from "../types/domain";
import type { Verdict } from "./derived";

export const SIMPLE_VERDICT: Record<Verdict, { label: string; help: string }> = {
  passed: { label: "Right", help: "Every checker said the answer is right." },
  disputed: {
    label: "Checkers disagree",
    help: "Some checkers said right, others said wrong. Often the answer is right but worded differently.",
  },
  failed: { label: "Wrong", help: "A checker said the answer is wrong." },
  unscored: { label: "Not marked", help: "A checker could not mark this answer." },
  error: { label: "No answer", help: "The AI crashed, so there was no answer to mark." },
};

export const SIMPLE_VERDICT_ORDER: Verdict[] = ["passed", "disputed", "failed", "unscored", "error"];

const REASON: Record<FailureCategory, string> = {
  correct: "All the checkers agreed: this answer is right.",
  retrieval_failure: "It did not find the page the question came from, and its answer was wrong.",
  generation_failure: "It found the right page, but still wrote the wrong answer.",
  evaluator_disagreement:
    "The checkers did not agree. One said right, another said wrong. Usually the answer is right but uses different words.",
  unsupported: "Its answer is not written anywhere in the pages it read.",
  contradicted: "Its answer says the opposite of the pages it read.",
  incorrect: "It answered from memory and got it wrong.",
  insufficient_evidence: "There was not enough information to mark this answer.",
  undetermined: "We could not tell why.",
};

/**
 * One sentence saying why a question ended the way it did. The verdict label
 * is shown next to it, so the sentence must never contradict the label:
 * "correct" is used only for passed answers, and anything else falls back to
 * the verdict's own help text.
 */
export function simpleReason(category: FailureCategory | null | undefined, verdict: Verdict): string {
  if (verdict === "error") return SIMPLE_VERDICT.error.help;
  if (verdict === "passed") return REASON.correct;
  if (category && category !== "correct" && REASON[category]) return REASON[category];
  return SIMPLE_VERDICT[verdict].help;
}

export type LookupMode =
  | { kind: "practice" }
  | { kind: "remark" }
  | { kind: "memory" }
  | { kind: "lookup"; pages: number | null }
  | { kind: "other" };

type RunLike = Pick<ExperimentRun, "adapter_id" | "simulated_components">;

/** How the AI got its answers in this run, read from the adapter that ran it. */
export function lookupMode(run: RunLike): LookupMode {
  if ((run.simulated_components?.length ?? 0) > 0) return { kind: "practice" };
  const adapter = run.adapter_id ?? "";
  if (adapter === "replay") return { kind: "remark" };
  if (adapter.includes("closed-book")) return { kind: "memory" };
  const k = adapter.match(/rag-k(\d+)/);
  if (k) return { kind: "lookup", pages: Number(k[1]) };
  if (adapter.includes("rag")) return { kind: "lookup", pages: null };
  return { kind: "other" };
}

function modeText(mode: LookupMode): string {
  switch (mode.kind) {
    case "practice":
      return "practice run with a pretend AI";
    case "remark":
      return "same answers, marked again";
    case "memory":
      return "answers from memory";
    case "lookup":
      return mode.pages === null
        ? "looks things up first"
        : `looks up ${mode.pages} ${mode.pages === 1 ? "page" : "pages"} first`;
    default:
      return "";
  }
}

/** "qwen3:4b-instruct" -> "Qwen3 4B". Unknown shapes are returned as they are. */
export function friendlyModel(modelId: string | null | undefined): string | null {
  if (!modelId) return null;
  const [family, tag = ""] = modelId.split(":");
  const name = family.charAt(0).toUpperCase() + family.slice(1);
  const size = tag.match(/(\d+(?:\.\d+)?)b/i);
  return size ? `${name} ${size[1]}B` : name;
}

/** Everyday wording for the EXP-002 changes; other names are shown as they are. */
const PLAIN_TWIST: Record<string, string> = {
  "least-similar passage added first": "an unrelated page added first",
  "free-form answer template": "asked for full-sentence answers",
  "passages in reversed order": "pages in reversed order",
};

const SKIP_SEGMENT = /^(EXP-\d+|T=0(\.0)?|top-\d+( retrieval)?|closed book|.*:.*)$/i;

/**
 * The part of an experiment name that says what was special about it,
 * e.g. "questions reworded" or "rubric v2". Empty when nothing is special.
 */
function twist(experimentName: string): string {
  const parts = experimentName.split(" · ").map((p) => p.trim());
  const extra: string[] = [];
  for (const p of parts) {
    if (/^T=/.test(p) && !/^T=0(\.0)?$/.test(p)) {
      extra.push("with more randomness");
    } else if (/^re-judge /.test(p)) {
      const k = p.match(/rag-k(\d+)/);
      if (k) extra.push(`originally looked up ${k[1]} pages`);
      else if (p.includes("closed")) extra.push("originally from memory");
      else if (p.includes("freeform")) extra.push("originally full-sentence answers");
    } else if (/^rubric (v\d+)$/i.test(p)) {
      extra.push(`checker rules ${p.split(" ")[1]}`);
    } else if (/^baseline/i.test(p)) {
      extra.push("no change");
    } else if (!SKIP_SEGMENT.test(p) && !/retrieval$/.test(p)) {
      extra.push(PLAIN_TWIST[p] ?? p);
    }
  }
  return extra.join(", ");
}

/** Group label for the run picker, from the "EXP-00x" prefix of the experiment name. */
export function runGroup(run: RunLike, experimentName: string | undefined): string {
  if (lookupMode(run).kind === "practice") return "Practice runs (pretend AI)";
  const exp = experimentName?.match(/^EXP-\d+/)?.[0];
  switch (exp) {
    // Keep these names in GROUP_ORDER below.
    case "EXP-001":
      return "Main test (EXP-001)";
    case "EXP-002":
      return "Tricky changes (EXP-002)";
    case "EXP-003":
      return "Marked again (EXP-003)";
    default:
      return exp ?? "Other runs";
  }
}

/** Display order of the run groups; unknown groups go last, alphabetically. */
const GROUP_ORDER = [
  "Main test (EXP-001)",
  "Tricky changes (EXP-002)",
  "Marked again (EXP-003)",
  "Practice runs (pretend AI)",
];

export function compareGroups(a: string, b: string): number {
  const ia = GROUP_ORDER.indexOf(a);
  const ib = GROUP_ORDER.indexOf(b);
  if (ia !== ib) return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  return a.localeCompare(b);
}

/** A short everyday name for a run, e.g. "Qwen3 4B, looks up 3 pages first". */
export function friendlyRunName(
  run: RunLike & Pick<ExperimentRun, "executed_model_ids">,
  experiment: { name?: string; model_id?: string } | undefined,
): string {
  const mode = lookupMode(run);
  if (mode.kind === "practice") return experiment?.name ?? "Practice run";
  const model = friendlyModel(run.executed_model_ids?.[0] ?? experiment?.model_id);
  const parts = [model, modeText(mode), experiment?.name ? twist(experiment.name) : ""].filter(
    (p): p is string => Boolean(p),
  );
  return parts.length > 0 ? parts.join(", ") : (experiment?.name ?? "Run");
}

/**
 * The run to show first: a real run (not simulated, not re-marked) that looks
 * things up with the most pages, earliest first. Falls back to the newest run.
 */
export function defaultRunId(
  runs: (RunLike & Pick<ExperimentRun, "run_id" | "started_at">)[],
): string | null {
  if (runs.length === 0) return null;
  const lookups = runs
    .map((r) => ({ r, m: lookupMode(r) }))
    .filter((x): x is { r: (typeof runs)[number]; m: { kind: "lookup"; pages: number | null } } =>
      x.m.kind === "lookup",
    )
    .sort(
      (a, b) =>
        (b.m.pages ?? 0) - (a.m.pages ?? 0) || a.r.started_at.localeCompare(b.r.started_at),
    );
  if (lookups.length > 0) return lookups[0].r.run_id;
  const real = runs.filter((r) => lookupMode(r).kind !== "practice");
  const pool = real.length > 0 ? real : runs;
  return [...pool].sort((a, b) => b.started_at.localeCompare(a.started_at))[0].run_id;
}
