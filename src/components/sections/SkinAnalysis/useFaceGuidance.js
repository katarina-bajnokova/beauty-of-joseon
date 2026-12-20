import { useEffect, useRef, useState } from "react";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

/**
 * Live face guidance for the camera.
 *
 * Runs MediaPipe Face Landmarker on the video stream a few times per second and
 * checks that the face is found, centred, at a good distance, well lit and sharp.
 * Capture should only be enabled once `ready` is true.
 */

const BASE = import.meta.env.BASE_URL;
const CHECK_INTERVAL_MS = 150;
const STABLE_MS = 600; // all checks must pass this long before capture unlocks

// Thresholds (fractions of the frame, 0-255 luminance, Laplacian variance)
const CENTRE_X = [0.35, 0.65];
const CENTRE_Y = [0.3, 0.62];
const FACE_HEIGHT = [0.38, 0.85];
const LIGHT = [70, 215];
const MIN_SHARPNESS = 30;

const SAMPLE = 96; // face crop is resized to SAMPLE x SAMPLE for light and blur checks

export const CHECKS = [
  { key: "face", label: "Face found" },
  { key: "centred", label: "Centred" },
  { key: "distance", label: "Distance" },
  { key: "light", label: "Light" },
  { key: "sharp", label: "Sharp" },
];

const EMPTY = { face: false, centred: false, distance: false, light: false, sharp: false };

function measureFace(ctx, video, box) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const sx = Math.max(0, box.minX * vw);
  const sy = Math.max(0, box.minY * vh);
  const sw = Math.min(vw - sx, (box.maxX - box.minX) * vw);
  const sh = Math.min(vh - sy, (box.maxY - box.minY) * vh);
  if (sw < 8 || sh < 8) return { brightness: 0, sharpness: 0 };

  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, SAMPLE, SAMPLE);
  const { data } = ctx.getImageData(0, 0, SAMPLE, SAMPLE);

  // Luminance (Rec. 601)
  const gray = new Float32Array(SAMPLE * SAMPLE);
  let sum = 0;
  for (let i = 0; i < gray.length; i++) {
    const g = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
    gray[i] = g;
    sum += g;
  }
  const brightness = sum / gray.length;

  // Sharpness: variance of the Laplacian (low variance = blurry)
  let lapSum = 0;
  let lapSq = 0;
  let n = 0;
  for (let y = 1; y < SAMPLE - 1; y++) {
    for (let x = 1; x < SAMPLE - 1; x++) {
      const i = y * SAMPLE + x;
      const lap = gray[i - SAMPLE] + gray[i + SAMPLE] + gray[i - 1] + gray[i + 1] - 4 * gray[i];
      lapSum += lap;
      lapSq += lap * lap;
      n++;
    }
  }
  const mean = lapSum / n;
  const sharpness = lapSq / n - mean * mean;

  return { brightness, sharpness };
}

function evaluate(landmarks, ctx, video) {
  if (!landmarks) {
    return { checks: EMPTY, message: "We can't see a face yet. Look at the camera." };
  }

  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const p of landmarks) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  const box = { minX, minY, maxX, maxY };

  // The preview is mirrored, so flip x to match what the user sees
  const cx = 1 - (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const height = maxY - minY;
  const { brightness, sharpness } = measureFace(ctx, video, box);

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

export default function useFaceGuidance(videoRef, active) {
  const [state, setState] = useState({
    status: "loading", // loading | running | unavailable
    checks: EMPTY,
    message: "Starting face guidance…",
    ready: false,
  });

  const landmarkerRef = useRef(null);

  // Load a video-mode Face Landmarker once
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(`${BASE}models`);
        const lm = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: `${BASE}models/face_landmarker.task` },
          runningMode: "VIDEO",
          numFaces: 1,
        });
        if (cancelled) lm.close();
        else landmarkerRef.current = lm;
      } catch (e) {
        console.warn("Face guidance unavailable:", e);
        if (!cancelled)
          setState((s) => ({ ...s, status: "unavailable", message: "" }));
      }
    })();
    return () => {
      cancelled = true;
      landmarkerRef.current?.close();
      landmarkerRef.current = null;
    };
  }, []);

  // Analyse the live video while the camera is open
  useEffect(() => {
    if (!active) return;

    const canvas = document.createElement("canvas");
    canvas.width = SAMPLE;
    canvas.height = SAMPLE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });

    let raf = 0;
    let last = 0;
    let passingSince = 0;
    let lastTs = -1;

    const tick = (now) => {
      raf = requestAnimationFrame(tick);
      if (now - last < CHECK_INTERVAL_MS) return;
      last = now;

      const video = videoRef.current;
      const lm = landmarkerRef.current;
      if (!video || !lm || video.readyState < 2 || !video.videoWidth) return;

      const ts = Math.max(Math.round(now), lastTs + 1); // timestamps must increase
      lastTs = ts;

      let landmarks = null;
      try {
        landmarks = lm.detectForVideo(video, ts).faceLandmarks?.[0] || null;
      } catch {
        return;
      }

      const { checks, message } = evaluate(landmarks, ctx, video);
      const allPass = Object.values(checks).every(Boolean);
      if (allPass) passingSince = passingSince || now;
      else passingSince = 0;
      const ready = allPass && now - passingSince >= STABLE_MS;

      setState((prev) => {
        const same =
          prev.status === "running" &&
          prev.message === message &&
          prev.ready === ready &&
          CHECKS.every(({ key }) => prev.checks[key] === checks[key]);
        return same ? prev : { status: "running", checks, message, ready };
      });
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [active, videoRef]);

  return state;
}
