# Beauty of Joseon: concept site with in-browser skin analysis

A concept website for the Korean skincare brand Beauty of Joseon, with a **skin analysis tool that runs entirely in the browser**. Take a selfie or upload a photo, and the site maps your face, analyses skin regions and builds a personalised routine from the brand's products.

**Live demo:** https://katarina-bajnokova.github.io/beauty-of-joseon/

> Student concept project, not affiliated with or endorsed by Beauty of Joseon. The skin analysis is an experiment and not medical or dermatological advice.

## Features

- **Brand storytelling home page:** hero video, value highlights, a heritage story, key ingredients and "find your ritual" product pairings, with smooth scrolling and scroll-triggered motion
- **Camera or photo upload:** capture a selfie with the webcam or upload an image
- **Face mapping:** MediaPipe Face Landmarker finds the face and splits it into regions (forehead, cheeks, nose, chin)
- **Skin analysis with TensorFlow.js:** each region is converted to the CIELAB colour space and analysed for oiliness, redness, texture, blemishes, skin tone, fine lines and hydration
- **Photo quality check:** a confidence score based on face size, sharpness and lighting, with tips to retake the photo
- **Personalised routine:** a rule-based engine turns the results into a skin type, morning and evening steps, and matching products
- **Private by design:** images are processed on your device and are never uploaded

## How the analysis works

```text
Photo / webcam ──► MediaPipe Face Landmarker ──► facial regions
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

## Tech stack

| Area | Tools |
| --- | --- |
| Frontend | React 19, React Router, Vite (Rolldown) |
| Computer vision | MediaPipe Tasks Vision (Face Landmarker), TensorFlow.js |
| Motion | Framer Motion, GSAP, Lenis smooth scroll |
| Styling | Sass, CSS Modules |
| Deployment | GitHub Pages (`gh-pages`) with SPA fallback |

## Project structure

```text
src/
├── pages/
│   ├── HomePage/                # Brand storytelling sections
│   └── SkinPage/                # Skin analysis experience
├── components/
│   ├── sections/
│   │   ├── HeroSection/ ValueHighlights/ HeritageStory/
│   │   ├── IngredientsSection/ RitualSection/
│   │   └── SkinAnalysis/        # Camera, upload, analysis and routine builder
│   ├── ui/                      # Shared UI (scroll hint)
│   └── utils/                   # FadeIn and Reveal animation helpers
└── data/rituals.js              # Product ritual data
public/models/                   # MediaPipe face landmarker model and WASM runtime
```

## Run it locally

Requires Node.js 20 or newer.

```bash
npm install
npm run dev       # http://localhost:5173/beauty-of-joseon/
npm run build     # production build in dist/
npm run deploy    # publish dist/ to GitHub Pages
```

The camera needs `localhost` or HTTPS to work.

## Team

Built by [Katarína Bajnoková](https://github.com/katarina-bajnokova) and Olga Ingelaere.
