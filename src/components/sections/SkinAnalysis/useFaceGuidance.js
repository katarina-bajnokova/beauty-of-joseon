import { useEffect, useRef, useState } from "react";
import { NO_FACE, faceBox, imageStats, judgeFace } from "./faceChecks";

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

const SAMPLE = 96; // face crop is resized to SAMPLE x SAMPLE for light and blur checks

export const CHECKS = [
  { key: "face", label: "Face found" },
  { key: "centred", label: "Centred" },
  { key: "distance", label: "Distance" },
  { key: "light", label: "Light" },
  { key: "sharp", label: "Sharp" },
];

const EMPTY = NO_FACE.checks;

function measureFace(ctx, video, box) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const sx = Math.max(0, box.minX * vw);
  const sy = Math.max(0, box.minY * vh);
  const sw = Math.min(vw - sx, (box.maxX - box.minX) * vw);
  const sh = Math.min(vh - sy, (box.maxY - box.minY) * vh);
  if (sw < 8 || sh < 8) return { brightness: 0, sharpness: 0 };

  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, SAMPLE, SAMPLE);
  return imageStats(ctx.getImageData(0, 0, SAMPLE, SAMPLE).data, SAMPLE);
}

function evaluate(landmarks, ctx, video) {
  if (!landmarks) return NO_FACE;

  const box = faceBox(landmarks);
  // The preview is mirrored, so flip x to match what the user sees
  const cx = 1 - (box.minX + box.maxX) / 2;
  const cy = (box.minY + box.maxY) / 2;
  const height = box.maxY - box.minY;
  return judgeFace({ cx, cy, height, ...measureFace(ctx, video, box) });
}

export default function useFaceGuidance(videoRef, active) {
  const [state, setState] = useState({
    status: "loading", // loading | running | unavailable
    checks: EMPTY,
    message: "Starting face guidance…",
    ready: false,
  });

  const landmarkerRef = useRef(null);

  // Load a video-mode Face Landmarker the first time the camera opens
  const [wanted, setWanted] = useState(false);
  if (active && !wanted) setWanted(true);

  useEffect(() => {
    if (!wanted) return;
    let cancelled = false;
    (async () => {
      try {
        const { FaceLandmarker, FilesetResolver } = await import(
          "@mediapipe/tasks-vision"
        );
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
  }, [wanted]);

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
