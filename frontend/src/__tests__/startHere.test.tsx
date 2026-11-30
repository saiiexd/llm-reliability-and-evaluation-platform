// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import App from "../App";
import { ApiClient } from "../api/client";
import { ConnectionProvider } from "../context/ConnectionContext";
import { listAllRuns } from "../data/dataAccess";
import { testCaseVerdict, verdictCounts } from "../lib/derived";
import {
  compareGroups,
  defaultRunId,
  friendlyModel,
  friendlyRunName,
  lookupMode,
  runGroup,
  simpleReason,
} from "../lib/simple";

describe("plain-language helpers", () => {
  it("reads how answers were produced from the adapter id", () => {
    expect(lookupMode({ adapter_id: "ollama-closed-book", simulated_components: [] })).toEqual({ kind: "memory" });
    expect(lookupMode({ adapter_id: "ollama-rag-k3-paraphrase", simulated_components: [] })).toEqual({
      kind: "lookup",
      pages: 3,
    });
    expect(lookupMode({ adapter_id: "replay", simulated_components: [] })).toEqual({ kind: "remark" });
    // Simulated wins over everything else.
    expect(lookupMode({ adapter_id: "rag-pipeline-v1", simulated_components: ["generation: mock"] })).toEqual({
      kind: "practice",
    });
  });

  it("shortens model ids", () => {
    expect(friendlyModel("qwen3:4b-instruct")).toBe("Qwen3 4B");
    expect(friendlyModel("gemma3:1b")).toBe("Gemma3 1B");
    expect(friendlyModel("mock-model")).toBe("Mock-model");
    expect(friendlyModel(null)).toBeNull();
  });

  it("names runs in everyday words, keeping what was special", () => {
    const real = { simulated_components: [], executed_model_ids: ["qwen3:4b-instruct"] };
    expect(
      friendlyRunName({ ...real, adapter_id: "ollama-rag-k3" }, { name: "EXP-001 · qwen3:4b-instruct · top-3 retrieval · T=0.0" }),
    ).toBe("Qwen3 4B, looks up 3 pages first");
    expect(
      friendlyRunName({ ...real, adapter_id: "ollama-closed-book" }, { name: "EXP-001 · qwen3:4b-instruct · closed book · T=0.0" }),
    ).toBe("Qwen3 4B, answers from memory");
    expect(
      friendlyRunName({ ...real, adapter_id: "ollama-rag-k3" }, { name: "EXP-001 · qwen3:4b-instruct · top-3 retrieval · T=0.8" }),
    ).toBe("Qwen3 4B, looks up 3 pages first, with more randomness");
    expect(
      friendlyRunName(
        { ...real, adapter_id: "ollama-rag-k3-paraphrase" },
        { name: "EXP-002 · qwen3:4b-instruct · top-3 · questions reworded" },
      ),
    ).toBe("Qwen3 4B, looks up 3 pages first, questions reworded");
    expect(
      friendlyRunName(
        { ...real, adapter_id: "ollama-rag-k3-distractor" },
        { name: "EXP-002 · qwen3:4b-instruct · top-3 · least-similar passage added first" },
      ),
    ).toBe("Qwen3 4B, looks up 3 pages first, an unrelated page added first");
    expect(
      friendlyRunName({ ...real, adapter_id: "replay" }, { name: "EXP-003 · re-judge exp001-qwen-closed · rubric v2" }),
    ).toBe("Qwen3 4B, same answers, marked again, originally from memory, checker rules v2");
  });

  it("groups runs by experiment", () => {
    const real = { adapter_id: "ollama-rag-k3", simulated_components: [] };
    expect(runGroup(real, "EXP-002 · x")).toBe("Tricky changes (EXP-002)");
    expect(runGroup(real, undefined)).toBe("Other runs");
    expect(runGroup({ adapter_id: "x", simulated_components: ["mock"] }, "EXP-001")).toBe("Practice runs (pretend AI)");
  });

  it("picks a real look-up run with the most pages, earliest first", () => {
    const runs = [
      { run_id: "closed", adapter_id: "ollama-closed-book", simulated_components: [], started_at: "2026-01-01T00:00" },
      { run_id: "k1", adapter_id: "ollama-rag-k1", simulated_components: [], started_at: "2026-01-01T00:01" },
      { run_id: "k3-late", adapter_id: "ollama-rag-k3", simulated_components: [], started_at: "2026-01-01T00:05" },
      { run_id: "k3-early", adapter_id: "ollama-rag-k3", simulated_components: [], started_at: "2026-01-01T00:02" },
      { run_id: "replay", adapter_id: "replay", simulated_components: [], started_at: "2026-01-01T00:09" },
    ];
    expect(defaultRunId(runs)).toBe("k3-early");
    expect(defaultRunId(runs.filter((r) => !r.adapter_id.includes("rag")))).toBe("replay");
    expect(defaultRunId([])).toBeNull();
  });

  it("explains outcomes from the backend category, never inventing one", () => {
    expect(simpleReason("retrieval_failure", "failed")).toMatch(/did not find the page/);
    expect(simpleReason("generation_failure", "failed")).toMatch(/right page/);
    expect(simpleReason(null, "disputed")).toMatch(/Some checkers said right/);
    expect(simpleReason("correct", "error")).toMatch(/crashed/);
  });

  it("never pairs a reason with a label it contradicts", () => {
    // Backend says "correct" but a check failed: do not say "this answer is right".
    expect(simpleReason("correct", "failed")).not.toMatch(/right\./);
    expect(simpleReason("correct", "failed")).toBe("A checker said the answer is wrong.");
    // A passed answer always gets the "right" sentence, whatever the category.
    expect(simpleReason("evaluator_disagreement", "passed")).toMatch(/this answer is right/);
  });

  it("orders run groups by experiment, not alphabetically", () => {
    const groups = ["Practice runs (pretend AI)", "Marked again (EXP-003)", "Other runs", "Tricky changes (EXP-002)", "Main test (EXP-001)"];
    expect([...groups].sort(compareGroups)).toEqual([
      "Main test (EXP-001)",
      "Tricky changes (EXP-002)",
      "Marked again (EXP-003)",
      "Practice runs (pretend AI)",
      "Other runs",
    ]);
  });
});

describe("Start here page (demo data)", () => {
  beforeEach(() => {
    localStorage.clear();
    localStorage.setItem("llm_reliability_data_mode", "fixture");
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  function renderAt(path: string) {
    const client = new ApiClient("http://localhost:8000/api/v1");
    vi.spyOn(client, "checkHealth").mockRejectedValue(new Error("offline"));
    return render(
      <ConnectionProvider client={client}>
        <MemoryRouter initialEntries={[path]}>
          <App />
        </MemoryRouter>
      </ConnectionProvider>,
    );
  }

  it("is the home page and explains the project in plain words", () => {
    renderAt("/");
    expect(screen.getByRole("heading", { name: /Can an AI answer quiz questions correctly\?/ })).toBeDefined();
    expect(screen.getByText("Look it up")).toBeDefined();
    expect(screen.getByRole("link", { name: "Start here" })).toBeDefined();
    expect(screen.getByRole("link", { name: /Open the researcher view/ }).getAttribute("href")).toBe("/overview");
  });

  it("shows the demo-data notice and the simulated notice", () => {
    renderAt("/");
    expect(screen.getByText(/Fixture data mode/)).toBeDefined();
    expect(screen.getByText(/Simulated run/)).toBeDefined();
  });

  it("scores the chosen run with the same verdicts as the Results page", () => {
    const run = listAllRuns().find((r) => r.result && r.result.test_case_results.length > 1)!;
    renderAt(`/?run=${run.run_id}`);
    const counts = verdictCounts(run.result!.test_case_results);
    expect(screen.getByText("answers were marked right by every checker.").previousSibling?.textContent).toContain(
      `${counts.passed} out of ${counts.total}`,
    );
    expect(screen.getAllByRole("listitem", { name: /^Question \d+:/ })).toHaveLength(counts.total);
  });

  it("steps through questions one at a time", () => {
    const run = listAllRuns().find((r) => r.result && r.result.test_case_results.length > 1)!;
    const cases = run.result!.test_case_results;
    renderAt(`/?run=${run.run_id}`);
    expect(screen.getByText(`Question 1 of ${cases.length}`)).toBeDefined();
    expect(screen.getByRole("heading", { name: cases[0].input_text })).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Next question" }));
    expect(screen.getByText(`Question 2 of ${cases.length}`)).toBeDefined();
    expect(screen.getByRole("heading", { name: cases[1].input_text })).toBeDefined();
  });

  it("filters to one outcome", () => {
    const run = listAllRuns().find(
      (r) => r.result && new Set(r.result.test_case_results.map(testCaseVerdict)).size > 1,
    )!;
    const verdicts = run.result!.test_case_results.map(testCaseVerdict);
    renderAt(`/?run=${run.run_id}`);
    const target = verdicts.find((v) => v !== verdicts[0])!;
    const label = { passed: "Right", disputed: "Checkers disagree", failed: "Wrong", unscored: "Not marked", error: "No answer" }[target];
    fireEvent.click(screen.getByRole("button", { name: new RegExp(`^${label} \\d+$`) }));
    const first = verdicts.indexOf(target);
    expect(screen.getByText(`Question ${first + 1} of ${verdicts.length}`)).toBeDefined();
  });

  it("keeps the Overview reachable at /overview", () => {
    renderAt("/overview");
    expect(screen.getByRole("heading", { name: /Is the model answering correctly\?/i })).toBeDefined();
  });
});
