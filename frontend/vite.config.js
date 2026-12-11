// Vite = the tool that runs the React app while you develop (npm run dev)
// and bundles it into plain HTML/CSS/JS for production (npm run build).
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1000 },  // charts library is big; fine for an internal tool
  server: {
    port: 5173,
    // While developing, calls to /api/... are forwarded to FastAPI on port 8000,
    // so the browser sees one address and no CORS setup is needed.
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
