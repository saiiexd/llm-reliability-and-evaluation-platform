# Part 4: AI models, prompts, speed and consistency

**Presenter:** Harshavardhan

## Your part in one sentence

Which AI models we used, how we run them on our own laptop, and how fast and how consistent
they are.

## Explain it simply

An LLM (Large Language Model) is an AI that reads text and writes text. Instead of paying for
an online service, we run small models on our own laptop with **Ollama**. That makes it free and
private, and we control every setting, so runs can be repeated.

## The models

| Model | Size | Used for |
|---|---|---|
| `qwen3:4b-instruct` | 4 billion parameters | Answering questions, and as the AI judge |
| `gemma3:1b` | 1 billion parameters | Answering questions (a smaller model to compare) |
| `nomic-embed-text` | embedding model | Turning text into vectors for search (Part 3) |

**Parameters** are the numbers a model learned in training. More parameters usually means a
smarter but slower model.

Hardware: a laptop with an **RTX 3050 GPU (6 GB)**. Small models were chosen so they fit in it.

## How we call the models

- Ollama offers the **same API format as OpenAI**, so we use the `openai` Python library and can
  switch to another server (vLLM, LM Studio) by changing one setting.
- Every call records **latency** (time taken) and **tokens** (text in and out, as reported by the
  server; never estimated).
- If a call fails, it is retried up to **3 times** with growing waits (exponential backoff).
- **Temperature** controls randomness: 0 = most predictable, 0.8 = more varied. Main runs used
  temperature 0 with a fixed **seed (42)**.

## Files to open

- `src/llm_reliability/providers/base.py` (timing, retries, token counts) and
  `openai_provider.py` (talking to Ollama).
- `src/llm_reliability/rag/pipeline.py` (the prompt text).
- `src/llm_reliability/analytics/consistency.py` (repeated-run consistency).
- In the console: **Analysis, Speed & cost** and **Consistency** tabs.

## Numbers to remember (EXP-001)

| Setup | AI judge "correct" |
|---|---|
| Qwen 4B, closed book (from memory) | 13% |
| Qwen 4B, top-3 passages | 58% |
| Gemma 1B, closed book | 7% |
| Gemma 1B, top-3 passages | 50% |

- Qwen vs Gemma with top-3: 35 vs 30 correct, p = 0.27, **not proven**. Also the judge is Qwen,
  so it may favour Qwen's answers (self-preference).
- **Speed:** Qwen about **119 ms** per answer closed book, **350 ms** with top-3, because the
  prompt grows from about **65 to 500 tokens**.
- **Consistency:** at temperature 0, **57 of 60** answers were identical on a re-run (3 differed
  only in length). At temperature 0.8, 50 of 60 identical across 3 runs, and only **1** verdict
  changed.

## Questions you may get

1. **Why local models instead of ChatGPT?** Free, private, and fully controlled, so every run can
   be repeated with the same settings. No API bills.
2. **Why these two models?** They fit in a 6 GB GPU, and two sizes (4B and 1B) let us compare a
   bigger and a smaller model.
3. **Is the bigger model better?** It looked better (35 vs 30) but it is not proven with 60
   questions, and the judge being Qwen is a confound.
4. **What is temperature?** A setting for randomness. At 0 the model picks the most likely words;
   higher values make answers more varied.
5. **If temperature is 0, why were 3 answers different?** Small differences can still come from
   the hardware and software. They changed the length of the answer, not the meaning.
6. **Why does retrieval make answers slower?** The prompt includes the passages, about 500 tokens
   instead of 65, and the model has to read all of it.
7. **What is a token?** A piece of a word that the model reads or writes. Costs and speed depend
   on tokens.
