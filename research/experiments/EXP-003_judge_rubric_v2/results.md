# EXP-003 results — does judge rubric v2 fix the judge problems found in EXP-001? (RQ3)

All numbers come from the persisted runs and `scripts/run_rejudge_study.py` (its analysis step).
The full tables are in `results_tables.md`, the machine-readable report in `results.json`, and the 8 runs with their definitions in `runs.tar.gz`. The
design and hypotheses (`definition.md`) were committed before any v2 judgement was produced.

## 1. Execution record

| Source (answers fixed) | Arms | When (UTC) | Code commit recorded by the runs |
|---|---|---|---|
| EXP-001 `qwen-rag-k3` run 1 | v1 re-judge, v2 | 2026-11-19 17:40–17:44 | `dd1aabb` (old ID; see `../commit_id_map.md`) |
| EXP-001 `gemma-rag-k3` run 1 | v1 re-judge, v2 | 2026-11-19 17:45–17:48 | `80f0655` (old ID) |
| EXP-001 `qwen-closed` run 1 | v1 re-judge, v2 | 2026-11-20 09:42–09:45 | `9f22eec` |
| EXP-002 `freeform` run 1 | v1 re-judge, v2 | 2026-11-20 09:45–09:48 | `9f22eec`, `0d7b417` |

- The study stopped after the first two sources on 2026-11-19 and was resumed on 2026-11-20 with
  the same script, which skips arms that already have a run.
- The judge and rubric code (`evaluation/llm_judge.py`, `rag/faithfulness_judge.py`, the replay
  adapter and the study script) did not change after 2026-11-19 16:33 UTC, before the first arm
  ran. The commits between the two days changed commit messages, `run.py` and documentation only.
- Same machine (RTX 3050 6 GB), Ollama, judge `qwen3:4b-instruct`, temperature 0, seed 42,
  `max_tokens = 200`, JSON response format, for every arm.
- `ReplayAdapter` re-served the recorded answers, so no answer was regenerated. Every verdict
  change below comes from the judge.

## 2. Hypotheses vs results

| Hypothesis (from `definition.md`) | Verdict | Evidence |
|---|---|---|
| **H1 (E1).** Under v2, 0 abstentions are labelled `supported`; they are labelled `no_claim`. Fewer than 5% of non-abstaining answers are labelled `no_claim`. | **Partly supported** | All 8 abstentions in the RAG sources went from `supported` (v1) to `no_claim` (v2). But 11 of 172 non-abstaining answers (6.4%) were labelled `no_claim`, above the 5% bound: qwen-rag 1/54, gemma-rag 5/58, freeform 5/60. |
| **H2 (E2).** v2 changes correctness verdicts mostly fail→pass; its pass→fail changes are no more frequent than v1 judge-noise flips; Cohen's κ between the judge and SQuAD EM is higher under v2. | **First part supported; second met for 3 of 4 sources; third not supported** | 27 fail→pass vs 1 pass→fail over 240 answers. Judge noise was 0 flips everywhere, and v2 had 1 pass→fail (freeform). κ with SQuAD EM rose only for gemma-rag (0.60 → 0.71) and fell or stayed flat elsewhere (qwen-rag 0.45 → 0.44, qwen-closed 0.63 → 0.44, freeform 0.02 → 0.01). |
| **H3 (E3).** v2 has no more `output_validation_error`s than v1. | **Supported** | 0 judge failures in all 8 arms. The truncated judge output seen once in EXP-001 did not recur under v1 either, so E3's fix is untested. |

### Correctness judge, per source

| Source | n | Judge noise (v1 vs v1 again) | Correct: v1 → v2 | Flips →fail / →pass | McNemar p | κ vs SQuAD EM: v1 → v2 |
|---|---|---|---|---|---|---|
| qwen-rag-k3 | 60 | 0 flips | 35 → 44 | 0 / 9 | 0.004 | 0.45 → 0.44 |
| gemma-rag-k3 | 60 | 0 flips | 30 → 35 | 0 / 5 | 0.06 | 0.60 → 0.71 |
| qwen-closed | 60 | 0 flips | 8 → 12 | 0 / 4 | 0.13 | 0.63 → 0.44 |
| freeform (EXP-002) | 60 | 0 flips | 39 → 47 | 1 / 9 | 0.02 | 0.02 → 0.01 |

## 3. What the results show

**Observed:**

- **The judge is deterministic on identical inputs.** Re-judging with the same v1 rubric changed
  0 of 240 correctness verdicts and 0 of 168 faithfulness verdicts. The verdict "flips" seen in
  EXP-002 therefore come from changes in the answers (including small changes in wording), not
  from randomness in the judge.
- **The abstention problem (E1) is fixed.** Every abstention ("I don't know") is now `no_claim`,
  so it no longer counts as a faithful answer.
- **v2 introduced a new error: some short answers are labelled `no_claim`.** The 11 non-abstaining
  `no_claim` cases were read one by one (by an LLM reviewer, not a human annotator):
  - 5 are abstentions in other words ("You do not know.", "The provided context does not
    specify…"), all in the free-form source. The pre-registered abstention rule only matches
    "I don't know", so they were counted as answers.
  - 1 is a malformed answer (`Teacher::p032`) that makes no claim.
  - 5 are short, substantive answers wrongly labelled `no_claim`, e.g. "Graph isomorphism problem"
    (twice, once per generator) and "Provide instruction in literacy and numeracy".
  Leaving out the 5 reworded abstentions, the rate is 6 of 167 (3.6%). That is below 5%, but this
  adjustment was not planned, so the pre-registered verdict stays "not met".
- **v2 is more lenient on correctness, almost only in one direction.** It added 27 passes and
  removed 1. The increase is significant for qwen-rag-k3 (p = 0.004) and freeform (p = 0.02).
- **Of the 27 new passes, 8 are answers SQuAD EM also accepts**, e.g. "pharma", "the Henry Cole
  wing", "covert lawbreaking". v1 had marked these `partially_correct`. They are the surface
  variants E2 targeted: v1 shows the judge only the first gold answer.
- **The other 19 are answers SQuAD EM rejects.** Most are sentences that contain the gold answer
  ("Detention is one of the most common punishments in schools in Singapore."). Some are looser,
  e.g. a description of the graph isomorphism problem instead of its name, or "pharmakeia" for
  the gold "pharma".
- **Agreement with SQuAD EM fell for three of four sources.** The new passes are mostly answers EM
  rejects, so the judge and EM now disagree more.

**Interpretation (not measured):**

- H2's κ criterion assumed that agreeing with SQuAD EM means being more correct. EXP-001 showed EM
  is too strict for sentence answers, so falling κ does not show that v2 is worse. It does not
  show that v2 is better either.
- **Whether v2 is more accurate than v1 cannot be decided from this data.** That needs human
  correctness labels for at least the 28 changed cases. Those labels were not collected (see
  Limitations); `research/annotation/` has the sheet and the agreement tooling.
- Practical consequence for the platform: rubric v2 is the better default for **faithfulness**
  (abstentions are no longer rewarded), with a known false-`no_claim` rate of about 3% on short
  answers here. For **correctness**, v2 gives higher pass rates than v1. Results under v1 and v2
  must not be compared with each other, and the rubric version is recorded with every run so the
  console can keep them apart.

## 4. Limitations

- **No human ground truth.** Every statement about which rubric is *right* is an automated inspection by
  an LLM, not a human annotation. This is the main limitation of the study and of RQ3.
- **Self-judging.** In the qwen sources, qwen3:4b-instruct judges its own answers, as in EXP-001.
- **n = 60 per source, one judge model, one machine.** Determinism was shown for this setup only
  (temperature 0, fixed seed, local Ollama). Hosted APIs may not behave the same way.
- **One dataset (SQuAD v1.1 subset).** Short extractive answers. Other tasks may show different
  rubric effects.
- **The abstention rule is a string match.** It missed reworded abstentions (5 cases). A future
  study should define abstention with a broader rule, fixed before the run.

## 5. Next steps

1. Collect human correctness labels for the 28 changed verdicts and the 11 non-abstaining
   `no_claim` cases, then report judge accuracy vs humans for v1 and v2 (RQ3).
2. Revise the faithfulness rubric so that short noun-phrase answers count as claims, and re-run
   this study unchanged on the same answers.
3. Use a judge from a different model family to remove self-judging.
