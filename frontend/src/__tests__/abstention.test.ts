import { describe, expect, it } from "vitest";
import { isAbstention, squadNormalize } from "../lib/abstention";

describe("abstention detection", () => {
  it("normalizes text the SQuAD way", () => {
    expect(squadNormalize("The  Eiffel Tower!")).toBe("eiffel tower");
    expect(squadNormalize("I don't know.")).toBe("i dont know");
  });

  it("detects 'I don't know' answers", () => {
    expect(isAbstention("I don't know")).toBe(true);
    expect(isAbstention("i DON'T know.")).toBe(true);
  });

  it("does not flag real or missing answers", () => {
    expect(isAbstention("complexity classes")).toBe(false);
    expect(isAbstention("I don't know much, but it is 1947")).toBe(false);
    expect(isAbstention(null)).toBe(false);
    expect(isAbstention("")).toBe(false);
  });
});
