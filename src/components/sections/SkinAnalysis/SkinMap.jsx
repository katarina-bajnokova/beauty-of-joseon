import { useState } from "react";
import styles from "./SkinMap.module.scss";

/**
 * Visual results: the analysed photo with each measured face zone highlighted.
 * Every zone shows a number and a text level, so the map never relies on colour alone.
 */

const ZONES = [
  { key: "forehead", label: "Forehead", group: "tzone", region: "forehead" },
  { key: "nose", label: "Nose", group: "tzone", region: "nose" },
  { key: "leftCheek", label: "Cheek (left in photo)", group: "cheeks", region: "left" },
  { key: "rightCheek", label: "Cheek (right in photo)", group: "cheeks", region: "right" },
];

const LAYERS = [
  {
    key: "shine",
    label: "Shine",
    describe: "Shine is estimated from brightness and how even it is across the zone.",
    value: (r) => r.oiliness,
  },
  {
    key: "redness",
    label: "Redness",
    describe: "Redness is the average red-green value of the skin in CIELAB colour space.",
    value: (r) => r.redness,
  },
  {
    key: "texture",
    label: "Texture",
    describe: "Texture is the amount of fine edges (Sobel filter), so visible pores and bumps score higher.",
    value: (r) => 100 - r.texture,
  },
];

function level(score) {
  if (score >= 65) return { text: "High", cls: "high" };
  if (score >= 35) return { text: "Moderate", cls: "moderate" };
  return { text: "Low", cls: "low" };
}

const pct = (v, total) => `${((v / total) * 100).toFixed(2)}%`;

export default function SkinMap({ imageUrl, zones, regionalAnalysis }) {
  const [layerKey, setLayerKey] = useState("shine");

  if (!imageUrl || !zones || !regionalAnalysis) return null;

  const layer = LAYERS.find((l) => l.key === layerKey);
  const { imageWidth: W, imageHeight: H, boxes } = zones;

  const items = ZONES.map((z, i) => {
    const box = boxes[z.key];
    const result = regionalAnalysis[z.group]?.[z.region];
    if (!box || !result) return null;
    const score = Math.round(Math.max(0, Math.min(100, layer.value(result))));
    return { ...z, n: i + 1, box, score, lvl: level(score) };
  }).filter(Boolean);

  return (
    <section className={styles.skinMap} aria-labelledby="skin-map-title">
      <div className={styles.header}>
        <h2 id="skin-map-title">Your skin map</h2>
        <p>
          See how each zone of your face measured. Choose what to show:
        </p>
        <div className={styles.toggles} role="group" aria-label="Map layer">
          {LAYERS.map((l) => (
            <button
              key={l.key}
              type="button"
              className={l.key === layerKey ? styles.active : ""}
              aria-pressed={l.key === layerKey}
              onClick={() => setLayerKey(l.key)}
            >
              {l.label}
            </button>
          ))}
        </div>
      </div>

      <div className={styles.body}>
        <figure className={styles.photo}>
          <div className={styles.frame} style={{ aspectRatio: `${W} / ${H}` }}>
            <img src={imageUrl} alt="Your analysed photo with highlighted face zones" />
            {items.map((it) => (
              <div
                key={it.key}
                className={`${styles.zone} ${styles[it.lvl.cls]}`}
                style={{
                  left: pct(it.box.minX, W),
                  top: pct(it.box.minY, H),
                  width: pct(it.box.maxX - it.box.minX, W),
                  height: pct(it.box.maxY - it.box.minY, H),
                }}
                aria-hidden="true"
              >
                <span className={styles.badge}>{it.n}</span>
              </div>
            ))}
          </div>
          <figcaption>{layer.describe} Lighting and camera quality affect the result.</figcaption>
        </figure>

        <ol className={styles.legend} aria-label={`${layer.label} by zone`}>
          {items.map((it) => (
            <li key={it.key}>
              <span className={styles.num} aria-hidden="true">{it.n}</span>
              <span className={styles.zoneName}>{it.label}</span>
              <span className={`${styles.level} ${styles[it.lvl.cls]}`}>
                {layer.label}: {it.lvl.text}
              </span>
              <span className={styles.bar} aria-hidden="true">
                <span style={{ width: `${it.score}%` }} />
              </span>
              <span className={styles.score}>{it.score}/100</span>
            </li>
          ))}
        </ol>
      </div>

      <p className={styles.note}>
        This is a colour and texture measurement for fun and guidance, not a medical or dermatological assessment.
      </p>
    </section>
  );
}
