import { defineConfig } from "vite";

export default defineConfig(({ command }) => ({
  // Production uses /practice/, development uses /
  base: command === "build" ? "/practice/" : "/",

  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8787",
      "/ws": {
        target: "ws://127.0.0.1:8787",
        ws: true,
      },
    },
  },
}));