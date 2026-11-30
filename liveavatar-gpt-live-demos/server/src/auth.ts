/**
 * Who is starting this meeting (deployed mode, AVATAR_AUTH=openwebui).
 *
 * The login belongs to Open WebUI; this app mints none of its own. The
 * student's Open WebUI session token arrives one of three ways, first found
 * wins:
 *
 *   1. `openwebui_token` in the start request — Open WebUI's "Talk to the
 *      avatar" button hands it to the page in the URL fragment (couple.ts);
 *   2. `Authorization: Bearer <token>`;
 *   3. Open WebUI's own `token` cookie — /practice/ is on Open WebUI's
 *      hostname, so the browser sends it along.
 *
 * It is checked with GET /api/v1/auths/ (openwebui.ts → whoAmI). Only a
 * browser-session token identifies a person there (v0.13 answers API keys
 * with 403), and a meeting must belong to a known student, so an API key is
 * refused in this mode. The server-side OPENWEBUI_STUDENT_TOKEN (local
 * testing) is never used here: it would let anyone start meetings as that
 * student.
 *
 * With AVATAR_AUTH=none (the local default) nothing is checked; the token,
 * if any, is used only to save the meeting as an Open WebUI chat, as before.
 */

import type { IncomingMessage } from "node:http";
import { whoAmI, type OpenWebUIUser } from "./openwebui";

export interface Student {
  token: string;
  user: OpenWebUIUser;
}

export type AuthResult =
  | { ok: true; student: Student }
  | { ok: false; status: 401 | 503; message: string; detail: string };

export const SIGN_IN_MESSAGE = "Please sign in to Open WebUI first, then open the meeting from your family's chat.";

/** Open WebUI's session cookie, if the browser sent one. */
export function cookieToken(req: IncomingMessage): string {
  for (const part of (req.headers.cookie ?? "").split(";")) {
    const eq = part.indexOf("=");
    if (eq > 0 && part.slice(0, eq).trim() === "token") {
      try {
        return decodeURIComponent(part.slice(eq + 1).trim());
      } catch {
        return "";
      }
    }
  }
  return "";
}

export function bearerToken(req: IncomingMessage): string {
  const m = /^Bearer\s+(.+)$/i.exec(req.headers.authorization ?? "");
  return m?.[1]?.trim() ?? "";
}

export async function authenticate(req: IncomingMessage, bodyToken: unknown): Promise<AuthResult> {
  const token =
    (typeof bodyToken === "string" && bodyToken.trim()) || bearerToken(req) || cookieToken(req);
  if (!token) return { ok: false, status: 401, message: SIGN_IN_MESSAGE, detail: "no Open WebUI token" };
  let user: OpenWebUIUser | null;
  try {
    user = await whoAmI(token);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    // whoAmI throws "(HTTP <status>)" for a token Open WebUI answered about. No
    // status (network) or a 5xx is Open WebUI's trouble, not the student's.
    const status = Number(/HTTP (\d+)/.exec(detail)?.[1] ?? 0);
    const unreachable = status === 0 || status >= 500;
    return unreachable
      ? { ok: false, status: 503, message: "The practice meeting is unavailable right now. Please try again later.", detail }
      : { ok: false, status: 401, message: SIGN_IN_MESSAGE, detail };
  }
  if (!user) {
    return { ok: false, status: 401, message: SIGN_IN_MESSAGE, detail: "token is an API key (no person behind it)" };
  }
  if (user.role === "pending") {
    return {
      ok: false,
      status: 401,
      message: "Your Open WebUI account is waiting for approval. Ask your instructor, then try again.",
      detail: `account ${user.email} is pending approval`,
    };
  }
  return { ok: true, student: { token, user } };
}
