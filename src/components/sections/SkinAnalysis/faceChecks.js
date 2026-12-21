/**
 * Pure scoring functions for the live face guidance.
 * Kept free of React and the camera so they can be unit tested.
 */

// Thresholds (fractions of the frame, 0-255 luminance, Laplacian variance)
export const CENTRE_X = [0.35, 0.65];
export const CENTRE_Y = [0.3, 0.62];
export const FACE_HEIGHT = [0.38, 0.85];
export const LIGHT = [70, 215];
export const MIN_SHARPNESS = 30;

export const NO_FACE = {
  checks: { face: false, centred: false, distance: false, light: false, sharp: false },
  message: "We can't see a face yet. Look at the camera.",
};

/** Bounding box of the landmarks, in 0-1 frame coordinates. */
export function faceBox(landmarks) {
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const p of landmarks) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  return { minX, minY, maxX, maxY };
}

/**
 * Brightness (mean Rec. 601 luminance) and sharpness (variance of the
 * Laplacian, low = blurry) of a square RGBA image.
 */
export function imageStats(rgba, size) {
  const gray = new Float32Array(size * size);
  let sum = 0;
  for (let i = 0; i < gray.length; i++) {
    const g = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
    gray[i] = g;
    sum += g;
  }
  const brightness = sum / gray.length;

  let lapSum = 0;
  let lapSq = 0;
  let n = 0;
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const i = y * size + x;
      const lap = gray[i - size] + gray[i + size] + gray[i - 1] + gray[i + 1] - 4 * gray[i];
      lapSum += lap;
      lapSq += lap * lap;
      n++;
    }
  }
  const mean = lapSum / n;
  const sharpness = lapSq / n - mean * mean;

  return { brightness, sharpness };
}

/**
 * Turns face measurements into pass/fail checks and one hint for the user.
 * `cx` is already mirrored to match the preview the user sees.
 */
export function judgeFace({ cx, cy, height, brightness, sharpness }) {
  const checks = {
    face: true,
    centred: cx >= CENTRE_X[0] && cx <= CENTRE_X[1] && cy >= CENTRE_Y[0] && cy <= CENTRE_Y[1],
    distance: height >= FACE_HEIGHT[0] && height <= FACE_HEIGHT[1],
    light: brightness >= LIGHT[0] && brightness <= LIGHT[1],
    sharp: sharpness >= MIN_SHARPNESS,
  };

  let message = "Perfect, hold still and capture.";
  if (height < FACE_HEIGHT[0]) message = "Move a little closer.";
  else if (height > FACE_HEIGHT[1]) message = "Move back a little.";
  else if (cx < CENTRE_X[0]) message = "Move a little to the right.";
  else if (cx > CENTRE_X[1]) message = "Move a little to the left.";
  else if (cy < CENTRE_Y[0]) message = "Move down a little, or tilt the camera up.";
  else if (cy > CENTRE_Y[1]) message = "Move up a little, or tilt the camera down.";
  else if (brightness < LIGHT[0]) message = "More light, please. Face a window or lamp.";
  else if (brightness > LIGHT[1]) message = "Too bright. Avoid direct light on your face.";
  else if (!checks.sharp) message = "Hold still, the image is blurry.";

  return { checks, message };
}
