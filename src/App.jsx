import { lazy, Suspense } from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import HomePage from "./pages/HomePage/HomePage.jsx";

// The analysis pages (and the AI libraries they use) load only when visited
const SkinPage = lazy(() => import("./pages/SkinPage/SkinPage.jsx"));
const SkinUpload = lazy(() =>
  import("./components/sections/SkinAnalysis/SkinUpload.jsx")
);

function PageLoader() {
  return (
    <p className="page-loader" role="status">
      Loading…
    </p>
  );
}

function App() {
  return (
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <Suspense fallback={<PageLoader />}>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/skin-upload" element={<SkinUpload />} />
        <Route path="/skin-page" element={<SkinPage />} />

        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      </Suspense>
    </BrowserRouter>
  );
}

export default App;
