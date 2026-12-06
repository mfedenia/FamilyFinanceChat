import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

// Relative base (`./`) so the built frontend works identically whether served
// at `/` (local dev / direct server) or behind Caddy at `/avatar/`.
export default defineConfig({
  base: "./",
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
      },
    },
  },
});
