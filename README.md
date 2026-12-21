# Beauty of Joseon: concept site with in-browser skin analysis

[![CI](https://github.com/katarina-bajnokova/beauty-of-joseon/actions/workflows/ci.yml/badge.svg)](https://github.com/katarina-bajnokova/beauty-of-joseon/actions/workflows/ci.yml)

<p align="center">
  <img src="docs/demo.gif" width="640" alt="Demo: the home page scrolls into the skin analysis, the camera guides the user to move closer until every check passes, the photo is analysed and the skin map switches between shine, redness and texture." />
</p>
<p align="center"><sub>Recorded in Chrome with a still photo as the camera feed.</sub></p>

A concept website for the Korean skincare brand Beauty of Joseon, with a **skin analysis tool that runs entirely in the browser**. Take a selfie or upload a photo, and the site maps your face, analyses skin regions and builds a personalised routine from the brand's products.

**Live demo:** https://katarina-bajnokova.github.io/beauty-of-joseon/

> Student concept project, not affiliated with or endorsed by Beauty of Joseon. The skin analysis is an experiment and not medical or dermatological advice.

## Features

- **Cinematic home page:** full-screen hero video with a scroll-driven zoom that takes you straight to the skin analysis (mouse, touch or keyboard)
- **Upload or take a photo:** upload a selfie, or take one with your webcam
- **Live face guidance:** while the camera is open, MediaPipe tracks your face in real time and checks that it is found, centred, at the right distance, well lit and sharp (Laplacian variance). Friendly hints like "Move a little closer" or "More light, please" guide you, and Capture only unlocks once every check has passed for a moment. Hints are announced to screen readers.
- **Face mapping:** MediaPipe Face Landmarker finds the face and splits it into regions (forehead, cheeks, nose, chin)
- **Skin analysis with TensorFlow.js:** each region is converted to the CIELAB colour space and analysed for oiliness, redness, texture, blemishes, skin tone, fine lines and hydration, with a confidence score based on face size, sharpness and lighting
- **Visual skin map:** your photo with the forehead, nose and cheeks highlighted, switchable between shine, redness and texture. Each zone has a number, a text level (low, moderate, high), a border style and a score, so it never relies on colour alone
- **Personalised routine:** a rule-based engine turns the results into a skin type and morning and evening steps with matching products
- **Brand storytelling:** value highlights, a heritage story and key ingredients below the analysis, with smooth scrolling and motion
- **Private by design:** images are processed on your device and are never uploaded
- **Fast first load:** the AI libraries are split out and only load when you open the analysis, with a loading message while the face model downloads

## How the analysis works

```text
Webcam ──► live guidance (MediaPipe, video mode): face · centred · distance · light · sharpness
   │                                   │ all checks pass → Capture unlocks
   ▼                                   ▼
Photo / upload ──► MediaPipe Face Landmarker ──► facial regions
                                               │
                                               ▼
                         TensorFlow.js tensor ops (RGB → CIELAB)
                         oiliness · redness · texture · blemishes
                         tone · fine lines · hydration · confidence
                                               │
                                               ▼
                 routine generator ──► skin type + AM/PM routine + products
```

The scores come from colour and texture measurements, not from a trained dermatology model. `skinModels.js` is prepared for optional trained acne, wrinkle and pore models (TensorFlow.js format), which the app uses if they are added to `public/models/`.

## Performance

The analysis page and its AI libraries (MediaPipe and TensorFlow.js) are lazy-loaded, so the home page only downloads what it needs. The face model starts loading when you open the analysis page, TensorFlow.js is fetched in the background once it is ready, and the camera's video model loads the first time you open the camera.

| | Before | After |
| --- | --- | --- |
| JavaScript on the home page | 1,616 kB (464 kB gzip) | 360 kB (123 kB gzip) |
| Lighthouse Performance | 99 | 99 |
| Lighthouse Accessibility | 100 | 100 |
| Lighthouse Best Practices | 96 | 100 |
| Lighthouse SEO | 90 | 100 |

Lighthouse 13.9 on the home page, default mobile settings with simulated throttling, run against a local production build (`npm run build && npm run preview`). After the change: First Contentful Paint 1.6 s, Largest Contentful Paint 1.6 s, Total Blocking Time 10 to 60 ms. Scores on the live site can differ slightly with network conditions.

## Tests

The scoring logic is covered by unit tests with [Vitest](https://vitest.dev/), and GitHub Actions runs lint, tests and the build on every push.

- `faceChecks.js`: the live guidance rules (distance, centring, light, sharpness and which hint is shown first), plus the brightness and Laplacian sharpness measurement
- `skinLevels.js`: how a zone score maps to low, moderate or high on the skin map
- `routineGenerator.js`: skin type detection (oily, dry, combination) and the generated routine
- `useProductRecommendations.js`: product ranking from the analysis scores

```bash
npm test
```

## Tech stack

| Area | Tools |
| --- | --- |
| Frontend | React 19, React Router, Vite (Rolldown) |
| Computer vision | MediaPipe Tasks Vision (Face Landmarker), TensorFlow.js |
| Motion | Framer Motion, GSAP, Lenis smooth scroll |
| Styling | Sass, CSS Modules |
| Quality | ESLint, Vitest, GitHub Actions, Lighthouse |
| Deployment | GitHub Pages (`gh-pages`) with SPA fallback |

## Project structure

```text
src/
├── pages/
│   ├── HomePage/                # Hero video and entry to the analysis
│   └── SkinPage/                # Upload, analysis, routine and brand sections
├── components/
│   ├── sections/
│   │   ├── ValueHighlights/ HeritageStory/ IngredientsSection/
│   │   └── SkinAnalysis/        # Camera, guidance, analysis, skin map and routine builder
│   │       └── __tests__/       # Unit tests for the scoring logic
│   ├── ui/                      # Shared UI (scroll hint)
│   └── utils/                   # FadeIn and Reveal animation helpers
public/models/                   # MediaPipe face landmarker model and WASM runtime
docs/demo.gif                    # README demo
```

## Run it locally

Requires Node.js 20 or newer.

```bash
npm install
npm run dev       # http://localhost:5173/beauty-of-joseon/
npm test          # unit tests
npm run build     # production build in dist/
npm run deploy    # publish dist/ to GitHub Pages
```

The camera needs `localhost` or HTTPS to work.

## Team

Built by [Katarína Bajnoková](https://github.com/katarina-bajnokova) and Olga Ingelaere.
