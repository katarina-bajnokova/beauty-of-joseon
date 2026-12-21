// src/pages/SkinPage/SkinPage.jsx
import React, { useRef, useState } from "react";
import useSkinAnalysis from "../../components/sections/SkinAnalysis/useSkinAnalysis";
import AIRoutineBuilder from "../../components/sections/SkinAnalysis/AIRoutineBuilder";
import ValueHighlights from "../../components/sections/ValueHighlights/ValueHighlights";
import IngredientsSection from "../../components/sections/IngredientsSection/IngredientsSection";
import HeritageStory from "../../components/sections/HeritageStory/HeritageStory";
import SkinMap from "../../components/sections/SkinAnalysis/SkinMap";
import CameraCapture from "../../components/sections/SkinAnalysis/CameraCapture";
import styles from "./SkinPage.module.scss";

function SkinPage() {
  const fileInputRef = useRef(null);
  const [cameraOpen, setCameraOpen] = useState(false);
  const hasCamera =
    typeof navigator !== "undefined" &&
    Boolean(navigator.mediaDevices?.getUserMedia);

  const {
    previewUrl,
    analysis,
    averageScore,
    recommended,
    handleImageUpload,
    handleFile,
    isLoading,
    modelStatus,
    imgRef,
    overlayRef,
  } = useSkinAnalysis();

  const handleUploadClick = () => {
    fileInputRef.current?.click();
  };

  const base = import.meta.env.BASE_URL;
  const isComplete = Boolean(analysis) && !isLoading;

  return (
    <section className={styles.skinPageSection}>
      <div
        className={`${styles.topRow} ${isComplete ? styles.topRowCollapsed : ""}`}
      >
        {/* LEFT VIDEO */}
        <div
          className={`${styles.heritageVideoPanel} ${
            isComplete ? styles.videoHidden : ""
          }`}
        >
          <video
            src={`${base}videos/heritage/skinanalysis1.mp4`}
            autoPlay
            loop
            muted
            playsInline
            className={styles.heritageVideo}
          />
        </div>

        {/* RIGHT VIDEO */}
        <div
          className={`${styles.rightVideoPanel} ${
            isComplete ? styles.videoHidden : ""
          }`}
        >
          <video
            src={`${base}videos/heritage/skinanalysis2.mp4`}
            autoPlay
            loop
            muted
            playsInline
            className={styles.rightVideo}
          />
        </div>

        {/* UPLOAD PANEL */}
        <div
          className={`${styles.uploadPanel} ${
            isComplete ? styles.panelHidden : ""
          }`}
        >
          <h2 className={styles.title}>
            {isComplete ? "Analysis Complete" : "Upload or Take a Photo"}
          </h2>

          <div className={styles.options}>
            <button className={styles.uploadBtn} onClick={handleUploadClick}>
              {isComplete ? "Upload Another Image" : "Upload Image"}
            </button>
            {hasCamera && (
              <button
                className={styles.cameraBtn}
                onClick={() => setCameraOpen(true)}
              >
                {isComplete ? "Retake with Camera" : "Take a Photo"}
              </button>
            )}
          </div>

          <input
            type="file"
            accept="image/*"
            ref={fileInputRef}
            hidden
            onChange={handleImageUpload}
          />

          <CameraCapture
            open={cameraOpen}
            onClose={() => setCameraOpen(false)}
            onCapture={handleFile}
          />

          <p className={styles.modelStatus} role="status" aria-live="polite">
            {modelStatus === "loading" && "Loading the face analysis model…"}
            {modelStatus === "error" &&
              "The face analysis model could not load. Please refresh the page."}
            {modelStatus === "ready" && isLoading && "Analysing your skin…"}
          </p>

          {previewUrl && (
            <div className={styles.previewWrap}>
              <img ref={imgRef} src={previewUrl} alt="Preview" />
              <canvas ref={overlayRef} className={styles.overlayCanvas} />
            </div>
          )}
        </div>
      </div>

      {/* RESULTS */}
      {analysis && (
        <>
          <SkinMap
            imageUrl={previewUrl}
            zones={analysis.zones}
            regionalAnalysis={analysis.regionalAnalysis}
          />
          <AIRoutineBuilder
            analysisData={{ analysis, averageScore, recommended }}
          />
          <ValueHighlights />
          <IngredientsSection />
          <HeritageStory />
        </>
      )}
    </section>
  );
}

export default SkinPage;
