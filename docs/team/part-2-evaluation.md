# Part 2: Answer checking (evaluators) and judge reliability (EXP-003)

**Presenter:** Anushka Jain

## Your part in one sentence

How the platform decides whether an answer is right, and whether we can trust the AI that does
the grading.

## Explain it simply

We never trust one checker. Imagine four teachers marking the same answer:

- one who wants the **exact words** from the answer key,
- one who ignores small things like "the" and punctuation,
- one who **reads for meaning** (an AI judge),
- one who checks that the answer **comes from the pages the student read** (faithfulness).

When they disagree, that is useful information. It often means the answer is right but worded
differently.

## The checkers

| Checker | What it does | Weakness |
|---|---|---|
| Exact match | Passes only if the answer equals the expected text (ignoring capitals and spaces) | Too strict: "in 1947" fails against "1947" |
| SQuAD match + F1 | Standard SQuAD scoring: removes punctuation and a/an/the, compares with any accepted answer; F1 gives partial credit for word overlap | Still words, not meaning |
| Correctness judge | An AI model compares the answer with the expected answer: correct / partially correct / incorrect. Only "correct" passes. | The judge is also an AI, so it can be wrong or biased |
| Faithfulness judge | An AI model checks whether the answer is supported by the retrieved passages: supported / unsupported / contradicted | Same as above |

The judge model was `qwen3:4b-instruct`, temperature 0, with a JSON reply format. If the judge's
reply is not valid JSON, the check is recorded as "not scored", never as a pass.

## EXP-003: can we trust the judge?

We took answers already saved and **only re-graded them**, so any change comes from the judge
alone (a "replay"). We compared rubric v1 (old grading instructions) with rubric v2 (new ones).

| Hypothesis | Result |
|---|---|
| H1: v2 labels "I don't know" answers as "no claim" (not "supported"), and fewer than 5% of real answers get "no claim" | **Partly supported.** All 8 abstentions became "no claim", but 11 of 172 real answers (6.4%) did too, above the 5% limit |
| H2: v2 changes verdicts mostly from fail to pass, and agrees better with SQuAD scoring | **Partly.** 27 fail to pass, only 1 pass to fail. But agreement with SQuAD did not improve: it rose for Gemma (κ 0.60 to 0.71) and fell or stayed flat for the others (Qwen closed book 0.63 to 0.44) |
| H3: v2 has no more judge errors than v1 | **Supported.** 0 judge failures in all 8 runs |

Judge noise: grading the same answers twice with v1 gave **0 changes**. The judge is consistent.

## Files to open

- `src/llm_reliability/evaluation/evaluators.py` (exact match), `squad_match.py` (SQuAD),
  `llm_judge.py` (correctness judge), `replay.py` (re-grading saved answers).
- `src/llm_reliability/rag/faithfulness_judge.py` (faithfulness judge).
- `research/experiments/EXP-003_judge_rubric_v2/results.md` (the results).

## Numbers to remember

- Same answers (Qwen 4B, top-3): exact match **30%**, SQuAD match **43%**, AI judge **58%**.
- Agreement between exact match and the judge: κ (kappa) **0.44 to 0.50**, "moderate".
- EXP-003: **0** judge changes on a re-grade; **27** fail to pass vs **1** pass to fail; **8 of 8**
  "I don't know" answers fixed; **6.4%** real answers wrongly given "no claim".

## Questions you may get

1. **Why use several checkers?** Each has a weakness. Exact match is too strict, the AI judge can
   be biased. Comparing them shows where grading is unreliable.
2. **What is an LLM judge?** Using an AI model to grade another AI's answer by meaning, instead
   of strict word matching.
3. **What is kappa (κ)?** How much two checkers agree after removing agreement that would happen
   by chance. 1 = perfect, 0 = chance level, 0.4 to 0.6 = moderate.
4. **Why is the judge not fully trusted?** It is the same family of model (Qwen) as one of the
   answering models, so it may favour its own answers. And it has not been compared with human
   grading yet. That is the next step: a 238-answer labelling sheet is ready.
5. **What was wrong with rubric v1?** It marked answers like "I don't know" as "supported" by the
   passages. v2 has a separate "no claim" label for them.
6. **Did v2 make the judge better?** It fixed that bug, but it became more lenient and did not
   agree better with SQuAD scoring. So it is not simply "better"; this is an honest negative result.
7. **What is a replay?** Re-grading answers we already saved, without asking the model again.
   That way only the judge changes.
