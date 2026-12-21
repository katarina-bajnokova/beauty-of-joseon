import { describe, expect, it } from "vitest";
import {
  analyzeSkinType,
  calculateTotalTime,
  generatePersonalizedRoutine,
} from "../routineGenerator";

const withRegions = (regionalAnalysis, extra = {}) => ({
  analysis: { regionalAnalysis, ...extra },
});

describe("analyzeSkinType", () => {
  it("defaults to normal when there is no analysis", () => {
    expect(analyzeSkinType(null)).toEqual({ type: "normal", concerns: [] });
  });

  it("uses the combination type from the regional analysis", () => {
    expect(analyzeSkinType(withRegions({ combinationType: "Combination (oily T-zone)" })).type).toBe(
      "combination"
    );
  });

  it("detects an oily T-zone from the numbers", () => {
    const r = analyzeSkinType(withRegions({ tzone: { oiliness: 75 }, cheeks: { dryness: 20 } }));
    expect(r.type).toBe("oily");
    expect(r.concerns).toContain("oily-t-zone");
  });

  it("calls oily T-zone with dry cheeks combination skin", () => {
    const r = analyzeSkinType(withRegions({ tzone: { oiliness: 75 }, cheeks: { dryness: 60 } }));
    expect(r.type).toBe("combination");
    expect(r.concerns).toEqual(expect.arrayContaining(["oily-t-zone", "dry-cheeks"]));
  });

  it("adds texture and hydration concerns", () => {
    const r = analyzeSkinType(
      withRegions({}, { texture: { smoothness: 40 }, hydration: { hydration: 30 } })
    );
    expect(r.concerns).toEqual(expect.arrayContaining(["rough-texture", "dehydration"]));
  });
});

describe("calculateTotalTime", () => {
  it("adds up step times in seconds", () => {
    expect(calculateTotalTime([{ time: "30 seconds" }, { time: "45 seconds" }])).toBe("1m 15s");
    expect(calculateTotalTime([{ time: "60 seconds" }])).toBe("1m");
  });
});

describe("generatePersonalizedRoutine", () => {
  it("builds AM and PM routines with tips for combination skin", () => {
    const routine = generatePersonalizedRoutine(
      withRegions({ tzone: { oiliness: 75 }, cheeks: { dryness: 60 } })
    );
    expect(routine.skinType).toBe("combination");
    expect(routine.amRoutine.length).toBeGreaterThan(0);
    expect(routine.pmRoutine.length).toBeGreaterThan(0);
    expect(routine.tips.some((t) => /T-zone/.test(t))).toBe(true);
  });
});
