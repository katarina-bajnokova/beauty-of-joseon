import styles from "./SkinAnalysis.module.scss";

export default function AnalyzingSteps({ scanProgress, isScanning }) {
  const steps = [
    "Analyzing image…",
    "Detecting facial regions…",
    "Measuring brightness…",
    "Evaluating skin texture…",
    "Preparing results…",
  ];

  if (!isScanning) return null;

  const currentStep = Math.min(
    Math.max(Math.floor(scanProgress * steps.length), 0),
    steps.length - 1
  );

  return (
    <div className={styles.analysisSteps}>
      <p>{steps[currentStep]}</p>
    </div>
  );
}
