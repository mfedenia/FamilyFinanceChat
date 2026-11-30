import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

// The web app and the orchestrator are one origin from the browser's point of
// view: in dev this proxy forwards /api and /ws to the server (:8787), in
// production the server serves web/dist itself.
//
// Two pages: index.html is the couple meeting (Tony + Antonella),
// tutor.html is the original Japanese-tutor demo.
export default defineConfig({
  // "/" unless VITE_BASE is set: the container image builds with
  // VITE_BASE=/practice/ for https://<host>/practice/ (see web/src/base.ts).
  base: process.env.VITE_BASE || "/",
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:8787",
      "/ws": { target: "ws://localhost:8787", ws: true },
    },
  },
  build: {
    rollupOptions: {
      input: {
        main: fileURLToPath(new URL("index.html", import.meta.url)),
        tutor: fileURLToPath(new URL("tutor.html", import.meta.url)),
      },
    },
  },
});
