# Part 6: Failure diagnosis, robustness (EXP-002) and statistics

**Presenter:** Akshit Gupta

## Your part in one sentence

How the platform explains why an answer failed, how the system reacts to small changes, and how
we know a difference is real and not luck.

## Explain it simply

A doctor does not just say "you are sick"; they find the cause. Our diagnosis does the same for
wrong answers: it looks at the evidence and names the step that failed. Robustness is like
testing a student with the same question in different words: a reliable student should give
the same answer.

## Failure diagnosis

The platform checks these rules **in order**; the first one that matches becomes the main
category, and other signals are kept as secondary findings.

| Order | Category | Meaning |
|---|---|---|
| 1 | Error | The model call crashed |
| 2 | Insufficient evidence | No checker could give a usable verdict |
| 3 | Evaluator disagreement | Two checkers of the same thing disagree |
| 4 | Retrieval failure | Search missed the right chunk, and the answer was wrong |
| 5 | Contradicted | The answer goes against the passages |
| 6 | Unsupported | The answer is not backed by the passages |
| 7 | Generation failure | Search found the right chunk, but the answer was still wrong |
| 8 | Correct | Everything passed |
| 9 | Incorrect | Wrong answer with no search involved (closed book) |
| 10 | Undetermined | Not enough information |

Search failure is checked before the faithfulness labels, so a failure is blamed on the
**earliest** step that failed. The platform only states what the evidence shows; deeper reasons
("the model got confused") are hypotheses that need their own experiment.

## EXP-002: robustness to small changes (Qwen 4B, top-3, 60 questions)

| Change | Results that flipped | Verdict |
|---|---|---|
| Nothing (repeat run: the noise level) | 1.7% | Baseline |
| Passages in reversed order | 5.0% | Stable (H1 supported) |
| Unrelated passage added first | 6.7% | Stable (H2 supported) |
| Question reworded (same meaning) | 19.3% | Sensitive (H3 supported) |
| Asked for full-sentence answers | Exact match 30% to 1.7%; AI judge 58% to 65% | Breaks strict checkers (H4 partly) |

With reworded questions, the search returned different passages for **42 of 57** questions,
and Hit@3 went from 86.7% to 83.3%.

## Statistics, simply

- **Confidence interval (Wilson, 95%):** with 60 questions, "58%" really means somewhere between
  about **46% and 70%**.
- **McNemar test:** compares two setups on the same questions, using only the questions where
  they disagree. p below 0.05 means the difference is probably real.
- **Cohen's kappa (κ):** agreement between two checkers beyond chance (1 perfect, 0 chance).
- **Pre-registration:** we wrote each hypothesis and committed it to Git **before** running the
  experiment, so we could not change the question after seeing the answer.

## Files to open

- `src/llm_reliability/diagnostics/diagnosis.py` (the rules), `taxonomy.py` (categories),
  `robustness.py` (perturbations).
- `src/llm_reliability/analytics/proportions.py` (Wilson intervals), `agreement.py` (kappa),
  `comparison.py`.
- `research/experiments/EXP-002_robustness/definition.md` and `results.md`.
- In the console: **Analysis, Why answers fail**.

## Numbers to remember

- 10 failure categories, checked in a fixed order.
- EXP-002: noise **1.7%**, reversed **5.0%**, unrelated passage **6.7%**, reworded **19.3%**.
- Top-3 Qwen run: **14** generation failures and **7** retrieval failures among answers that did
  not pass.

## Questions you may get

1. **How does the system decide the cause of a failure?** It checks fixed rules in order using
   recorded evidence: did the search find the right chunk, what did each checker say.
2. **Why check search before faithfulness?** To blame the earliest step that failed. If the
   right page was never found, a bad answer is a search problem first.
3. **What was the most surprising robustness result?** Rewording a question changed about 1 in 5
   results, while shuffling passages changed only 5%. One likely reason: for 42 of 57 reworded
   questions, the search returned different passages.
4. **Why does a "noise" run matter?** It shows how much results change with no change at all
   (1.7%). Other changes must be compared against that, not against zero.
5. **What is a p-value?** The chance of seeing a difference this big if there were really no
   difference. Small (below 0.05) means probably real.
6. **Why pre-register hypotheses?** So we cannot choose the question after seeing the results.
   It keeps the research honest.
7. **What did the full-sentence test show?** Exact match fell from 30% to 1.7% although the
   answers were still right, so strict checkers break when the answer style changes.
