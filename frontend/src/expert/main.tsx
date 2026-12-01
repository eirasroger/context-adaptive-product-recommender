import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { ExpertApp } from "./ExpertApp";
import "@fontsource-variable/inter";
import "../styles.css";
import "./expert.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ExpertApp />
  </StrictMode>,
);
