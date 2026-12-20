import { useRef, useEffect, useState, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import ScrollHint from "@/components/ui/ScrollHint/ScrollHint";
import styles from "./HomePage.module.scss";

const clamp = (n, min, max) => Math.max(min, Math.min(max, n));

function normalizeWheelDelta(e) {
  let d = e.deltaY;
  if (e.deltaMode === 1) d *= 16;
  if (e.deltaMode === 2) d *= window.innerHeight;
  return d;
}

// Scroll distance over which the hero video zooms in, then leads to the analysis
const ZOOM_END = 600;
const BUFFER = 80;
const MAX_ZOOM = 1.5;
const TRANSITION_MS = 400;

export default function HomePage() {
  const navigate = useNavigate();

  const viewportRef = useRef(null);
  const heroVideoRef = useRef(null);
  const timeoutRef = useRef(null);
  const rafRef = useRef(null);
  const vScrollRef = useRef(0);
  const leavingRef = useRef(false);

  const [fade, setFade] = useState(false);
  const [hideHint, setHideHint] = useState(false);

  const goToAnalysis = useCallback(() => {
    if (leavingRef.current) return;
    leavingRef.current = true;
    setFade(true);
    clearTimeout(timeoutRef.current);
    timeoutRef.current = setTimeout(() => navigate("/skin-page"), TRANSITION_MS);
  }, [navigate]);

  // Apply a scroll step from wheel, touch or keyboard: zoom the video, then move on
  const scrollBy = useCallback(
    (delta) => {
      setHideHint(true);
      vScrollRef.current = clamp(vScrollRef.current + delta, 0, ZOOM_END + BUFFER);

      if (rafRef.current) return;
      rafRef.current = requestAnimationFrame(() => {
        rafRef.current = null;
        const vScroll = vScrollRef.current;
        const video = heroVideoRef.current;
        if (video) {
          const progress = clamp(vScroll / ZOOM_END, 0, 1);
          video.style.transform = `scale(${1 + progress * (MAX_ZOOM - 1)})`;
        }
        if (vScroll >= ZOOM_END + BUFFER) goToAnalysis();
      });
    },
    [goToAnalysis]
  );

  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    el.focus();

    const onWheel = (e) => {
      if (e.ctrlKey) return;
      e.preventDefault();
      scrollBy(normalizeWheelDelta(e));
    };

    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      el.removeEventListener("wheel", onWheel);
      clearTimeout(timeoutRef.current);
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [scrollBy]);

  const touchStartYRef = useRef(0);

  const onTouchStart = useCallback((e) => {
    if (!e.touches?.length) return;
    touchStartYRef.current = e.touches[0].clientY;
  }, []);

  const onTouchMove = useCallback(
    (e) => {
      if (!e.touches?.length) return;
      e.preventDefault();
      const y = e.touches[0].clientY;
      const delta = (touchStartYRef.current - y) * 1.2;
      touchStartYRef.current = y;
      scrollBy(delta);
    },
    [scrollBy]
  );

  const onKeyDown = useCallback(
    (e) => {
      const keys = ["ArrowDown", "PageDown", " ", "ArrowUp", "PageUp"];
      if (!keys.includes(e.key)) return;
      e.preventDefault();
      scrollBy(e.key === "ArrowUp" || e.key === "PageUp" ? -120 : 120);
    },
    [scrollBy]
  );

  return (
    <div className={styles.homepageRoot}>
      <div
        ref={viewportRef}
        className={styles.viewport}
        tabIndex={0}
        onTouchStart={onTouchStart}
        onTouchMove={onTouchMove}
        onKeyDown={onKeyDown}
      >
        <div className={`${styles.layer} ${fade ? styles.fadeOut : ""}`}>
          <video
            ref={heroVideoRef}
            className={styles.video}
            src="/beauty-of-joseon/videos/video2.mp4"
            autoPlay
            loop
            muted
            playsInline
            poster="/beauty-of-joseon/images/heroFallback.png"
          />
          <div className={styles.gradient} />

          <div className={styles.heroContent}>
            <p className={styles.kicker}>2025 Collection</p>
            <p className={styles.brand}>BEAUTY OF JOSEON</p>

            <h1 className={styles.heroTitle}>
              Heritage-infused skincare <br />
              <span className={styles.italic}>reimagined for today</span>
            </h1>

            <p className={styles.heroSub}>
              Grounded in traditional Korean ingredients, elevated with modern
              formulations for luminous, calm skin.
            </p>
          </div>

          <ScrollHint
            label="Scroll down to explore"
            hidden={hideHint}
            onActivate={goToAnalysis}
          />
        </div>
      </div>
    </div>
  );
}
