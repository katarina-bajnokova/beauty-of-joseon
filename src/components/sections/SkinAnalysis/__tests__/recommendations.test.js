import { describe, expect, it } from "vitest";
import { getRecommendations } from "../useProductRecommendations";

describe("getRecommendations", () => {
  it("returns nothing without an analysis", () => {
    expect(getRecommendations(null)).toEqual([]);
  });

  it("returns three different products without internal scores", () => {
    const recs = getRecommendations({ metrics: { redness: 50, hydration: 50 } });
    expect(recs).toHaveLength(3);
    expect(new Set(recs.map((p) => p.id)).size).toBe(3);
    recs.forEach((p) => expect(p).not.toHaveProperty("score"));
  });

  it("puts a redness product first for very red skin", () => {
    const [top] = getRecommendations({
      metrics: { redness: 100, blemishScore: 100, hydration: 5, brightness: 90, smoothness: 90 },
    });
    expect(top.targets).toContain("redness");
  });

  it("puts a pore product first for congested, uneven texture", () => {
    const [top] = getRecommendations({
      metrics: { poreVisibility: 100, smoothness: 5, redness: 1, brightness: 95, hydration: 95 },
    });
    expect(top.targets).toEqual(expect.arrayContaining(["pore_visibility"]));
  });
});
