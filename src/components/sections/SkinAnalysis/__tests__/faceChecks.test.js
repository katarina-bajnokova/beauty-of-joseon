import { describe, expect, it } from "vitest";
import { faceBox, imageStats, judgeFace } from "../faceChecks";

const good = { cx: 0.5, cy: 0.45, height: 0.6, brightness: 140, sharpness: 120 };

describe("judgeFace", () => {
  it("passes every check for a centred, well lit, sharp face", () => {
    const { checks, message } = judgeFace(good);
    expect(Object.values(checks).every(Boolean)).toBe(true);
    expect(message).toMatch(/hold still and capture/);
  });

  it("asks the user to move closer when the face is small", () => {
    const r = judgeFace({ ...good, height: 0.2 });
    expect(r.checks.distance).toBe(false);
    expect(r.message).toBe("Move a little closer.");
  });

  it("asks the user to move back when the face fills the frame", () => {
    expect(judgeFace({ ...good, height: 0.95 }).message).toBe("Move back a little.");
  });

  it("gives a direction when the face is off centre", () => {
    expect(judgeFace({ ...good, cx: 0.2 }).message).toBe("Move a little to the right.");
    expect(judgeFace({ ...good, cx: 0.8 }).message).toBe("Move a little to the left.");
  });

  it("asks for more light in a dark room and less in harsh light", () => {
    expect(judgeFace({ ...good, brightness: 40 }).message).toMatch(/More light/);
    expect(judgeFace({ ...good, brightness: 240 }).message).toMatch(/Too bright/);
  });

  it("flags a blurry image", () => {
    const r = judgeFace({ ...good, sharpness: 5 });
    expect(r.checks.sharp).toBe(false);
    expect(r.message).toMatch(/blurry/);
  });

  it("fixes distance before position, so the user gets one hint at a time", () => {
    expect(judgeFace({ ...good, height: 0.2, cx: 0.9, brightness: 10 }).message).toBe(
      "Move a little closer."
    );
  });
});

describe("faceBox", () => {
  it("returns the bounding box of the landmarks", () => {
    const box = faceBox([
      { x: 0.4, y: 0.3 },
      { x: 0.6, y: 0.7 },
      { x: 0.5, y: 0.5 },
    ]);
    expect(box).toEqual({ minX: 0.4, minY: 0.3, maxX: 0.6, maxY: 0.7 });
  });
});

describe("imageStats", () => {
  const size = 16;
  const image = (pixel) => {
    const data = new Uint8ClampedArray(size * size * 4);
    for (let y = 0; y < size; y++)
      for (let x = 0; x < size; x++) {
        const v = pixel(x, y);
        data.set([v, v, v, 255], (y * size + x) * 4);
      }
    return data;
  };

  it("measures brightness as mean luminance", () => {
    expect(imageStats(image(() => 100), size).brightness).toBeCloseTo(100, 3);
  });

  it("scores a flat image as not sharp and a checkerboard as sharp", () => {
    const flat = imageStats(image(() => 128), size).sharpness;
    const checker = imageStats(image((x, y) => ((x + y) % 2 ? 255 : 0)), size).sharpness;
    expect(flat).toBeCloseTo(0, 5);
    expect(checker).toBeGreaterThan(1000);
  });
});
