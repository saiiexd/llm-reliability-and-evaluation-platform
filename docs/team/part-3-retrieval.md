# Part 3: Search (retrieval) and the RAG pipeline

**Presenter:** Venu Yadav

## Your part in one sentence

How the system finds the right pages for the AI to read before it answers, and how we measure
whether the search worked.

## Explain it simply

RAG means **Retrieval Augmented Generation**: first search (retrieve), then answer (generate),
like an open-book exam. If the student opens the wrong page, even a smart student may answer
wrongly. So we measure the search on its own, separately from the answer.

## How it works

1. **Chunking:** the SQuAD Wikipedia paragraphs are cut into pieces of at most **800 characters**,
   with **100 characters of overlap** so a sentence is not lost at a cut. This gives **378 chunks**.
2. **Embedding:** each chunk is turned into a list of numbers (a vector) by the
   `nomic-embed-text` model, running in Ollama. Texts with similar meaning get similar vectors.
3. **Searching:** the question is embedded the same way. Every chunk is scored by **cosine
   similarity** (how close two vectors point in the same direction), and the top K are returned.
4. **Prompt:** the top chunks are placed in the prompt: "Answer the question using only the
   context passages below. If the context does not contain the answer, say you do not know."
5. **Checking the search:** we know which paragraph each question came from, so we can check
   whether the search found it.

**Which chunk counts as "right"?** A chunk is relevant if it fully contains the first correct
answer from SQuAD. This rule is strict: sometimes another chunk also contains the answer.

## Search measures

| Measure | Simple meaning |
|---|---|
| Hit@K | Was a right chunk anywhere in the top K? Yes or no, averaged over questions |
| Recall@K | What share of all right chunks were found in the top K |
| Precision@K | What share of the K returned chunks were right |
| MRR | How high the first right chunk ranks: rank 1 = 1, rank 2 = 0.5, rank 3 = 0.33, not found = 0, averaged |

## Files to open

- `src/llm_reliability/rag/documents.py` (chunking), `embeddings.py`, `similarity.py`
  (cosine), `retriever.py` (top K search), `pipeline.py` (search + prompt + answer).
- `src/llm_reliability/rag/evaluators.py` (Hit@K, Recall@K, Precision@K, MRR).
- `src/llm_reliability/datasets/squad.py` (chunking settings and the relevance rule).
- In the console: **Analysis, Retrieval** tab.

## Numbers to remember (EXP-001)

- Search quality: **Hit@1 60%**, **Hit@3 86.7%**, **MRR 0.72**. Lenient Hit@3 (any chunk
  containing the answer text): **91.7%**.
- Search helps a lot: Qwen 4B correct answers (AI judge) **8 to 35 out of 60** (13% to 58%) from
  closed book to top-3. Statistically clear: p = 0.00000046 (McNemar test).
- Top-3 vs top-1: 35 vs 30 correct, p = 0.23, **not proven** with 60 questions.
- With top-3, prompts grow from about **65** to about **500** tokens, and answers take about
  **350 ms** instead of **119 ms**.

## Questions you may get

1. **What is RAG and why use it?** Search first, then answer. The model answers from real
   passages instead of memory, which is more accurate and can be checked.
2. **What is an embedding?** A list of numbers that represents the meaning of a text, so that
   similar texts get similar numbers.
3. **What is cosine similarity?** It measures the angle between two vectors: 1 means same
   direction (very similar), 0 means unrelated.
4. **Why 800 characters with 100 overlap?** Big enough to hold the answer with its context,
   small enough to keep prompts short. The overlap stops an answer from being cut in half at a
   chunk boundary.
5. **If search finds the right chunk, is the answer always right?** No. For Qwen top-3, only
   about 65% of questions with a search hit were answered correctly. That gap is a
   "generation failure".
6. **Why is top-3 not proven better than top-1?** With 60 questions, 35 vs 30 could be chance
   (p = 0.23). We would need more questions.
7. **What is a limitation of your search check?** The relevance rule is strict. Another chunk may
   also contain the answer, so a "miss" is not always a real miss. That is why we also report
   the lenient Hit@3 (91.7%).
