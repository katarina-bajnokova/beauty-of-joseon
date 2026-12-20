import { useEffect, useRef, useState } from "react";
import useFaceGuidance, { CHECKS } from "./useFaceGuidance";
import styles from "./CameraCapture.module.scss";

function stopTracks(streamRef) {
  const s = streamRef.current;
  if (s) {
    s.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
  }
}

/**
 * Reusable camera component:
 * - Opens webcam
 * - Shows live preview
 * - Captures a frame and returns it as a File via onCapture(file)
 */
export default function CameraCapture({ open, onClose, onCapture }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  const [error, setError] = useState(null);
  const [isReady, setIsReady] = useState(false);

  const guidance = useFaceGuidance(videoRef, open && isReady && !error);
  const guidanceOn = guidance.status !== "unavailable";
  const canCapture =
    isReady && !error && (!guidanceOn || guidance.ready);

  useEffect(() => {
    if (!open) return;

    let cancelled = false;

    const start = async () => {
      setError(null);
      setIsReady(false);

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "user",
            width: { ideal: 720 },
            height: { ideal: 1280 },
          },
          audio: false,
        });

        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        streamRef.current = stream;

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          setIsReady(true);
        }
      } catch (e) {
        setError(
          e?.name === "NotAllowedError"
            ? "Camera permission denied. Please allow camera access in your browser."
            : "Unable to access camera. Check permissions or device availability."
        );
      }
    };

    start();

    return () => {
      cancelled = true;
      stopTracks(streamRef);
    };
  }, [open]);

  const stopStream = () => stopTracks(streamRef);

  const handleClose = () => {
    stopStream();
    onClose?.();
  };

  const capture = async () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const w = video.videoWidth;
    const h = video.videoHeight;

    if (!w || !h) return;

    canvas.width = w;
    canvas.height = h;

    const ctx = canvas.getContext("2d");
    // Mirror the capture so the photo matches the selfie preview
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, w, h);

    const blob = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.92)
    );

    if (!blob) return;

    const file = new File([blob], `camera-selfie-${Date.now()}.jpg`, {
      type: "image/jpeg",
    });

    onCapture?.(file);

    // Close after capture (optional but usually best UX)
    handleClose();
  };

  // Close with the Escape key
  useEffect(() => {
    if (!open) return;
    const onKey = (e) => {
      if (e.key === "Escape") {
        stopTracks(streamRef);
        onClose?.();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className={styles.backdrop}
      role="dialog"
      aria-modal="true"
      aria-label="Take a photo"
    >
      <div className={styles.modal}>
        <div className={styles.header}>
          <h3 className={styles.title}>Take a photo</h3>
          <button
            className={styles.closeBtn}
            onClick={handleClose}
            aria-label="Close camera"
          >
            ✕
          </button>
        </div>

        <div className={styles.body}>
          {error ? (
            <p className={styles.error}>{error}</p>
          ) : (
            <>
              <div className={styles.viewfinder}>
                <video
                  ref={videoRef}
                  className={styles.video}
                  playsInline
                  muted
                  autoPlay
                />
                <div
                  className={`${styles.faceGuide} ${
                    guidance.ready ? styles.faceGuideReady : ""
                  }`}
                  aria-hidden="true"
                />
              </div>
              <p className={styles.hint} role="status" aria-live="polite">
                {!isReady
                  ? "Starting camera…"
                  : guidanceOn
                    ? guidance.message
                    : "Centre your face in the oval, in soft, even light."}
              </p>
              {isReady && guidanceOn && (
                <ul className={styles.checks} aria-label="Photo checks">
                  {CHECKS.map(({ key, label }) => (
                    <li
                      key={key}
                      className={guidance.checks[key] ? styles.checkOk : ""}
                    >
                      <span aria-hidden="true">
                        {guidance.checks[key] ? "✓" : "○"}
                      </span>{" "}
                      {label}
                      <span className={styles.srOnly}>
                        {guidance.checks[key] ? ": passed" : ": not yet"}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
              <canvas ref={canvasRef} className={styles.hiddenCanvas} />
            </>
          )}
        </div>

        <div className={styles.footer}>
          <button className={styles.secondaryBtn} onClick={handleClose}>
            Cancel
          </button>
          <button
            className={styles.primaryBtn}
            onClick={capture}
            disabled={!canCapture}
          >
            Capture & analyse
          </button>
        </div>
      </div>
    </div>
  );
}
