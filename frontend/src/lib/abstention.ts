/**
 * Detects "I don't know" answers in the console.
 *
 * Same rule as the backend (src/llm_reliability/evaluation/abstention.py):
 * normalize the text the SQuAD way (lowercase, remove punctuation, remove
 * a/an/the, single spaces), then compare with "i dont know".
 */
const ABSTENTION_PHRASES = new Set(["i dont know"]);

const PUNCTUATION = /[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/g;

export function squadNormalize(text: string): string {
  const lower = text.toLowerCase();
  const noPunctuation = lower.replace(PUNCTUATION, "");
  const noArticles = noPunctuation.replace(/\b(a|an|the)\b/g, " ");
  return noArticles.split(/\s+/).filter(Boolean).join(" ");
}

export function isAbstention(text: string | null | undefined): boolean {
  if (!text) return false;
  return ABSTENTION_PHRASES.has(squadNormalize(text));
}
