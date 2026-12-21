import { describe, expect, it } from "vitest";
import { level } from "../skinLevels";

describe("level", () => {
  it("labels scores below 35 as Low", () => {
    expect(level(0).text).toBe("Low");
    expect(level(34.9).text).toBe("Low");
  });

  it("labels 35 to 64 as Moderate", () => {
    expect(level(35).text).toBe("Moderate");
    expect(level(64).text).toBe("Moderate");
  });

  it("labels 65 and above as High", () => {
    expect(level(65)).toEqual({ text: "High", cls: "high" });
    expect(level(100).text).toBe("High");
  });
});
