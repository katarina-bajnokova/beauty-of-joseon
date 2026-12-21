/** Maps a 0-100 zone score to the label and style used on the skin map. */
export function level(score) {
  if (score >= 65) return { text: "High", cls: "high" };
  if (score >= 35) return { text: "Moderate", cls: "moderate" };
  return { text: "Low", cls: "low" };
}
