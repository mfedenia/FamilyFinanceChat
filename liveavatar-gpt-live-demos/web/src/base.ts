/// <reference types="vite/client" />
/**
 * Where this app is served. In dev and a plain `pnpm build` it is "/", so
 * every URL is exactly what it was. The container image is built with
 * VITE_BASE=/practice/ (Caddy serves it at https://<host>/practice/ and strips
 * the prefix), so "/api/couple/start" becomes "/practice/api/couple/start".
 *
 * Use it for every request this page makes to its own server: /api/* and the
 * session websocket's ws_path.
 */
export function appUrl(path: string): string {
  return import.meta.env.BASE_URL + path.replace(/^\/+/, "");
}
