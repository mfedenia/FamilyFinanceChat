/**
 * Websocket tickets (deployed mode, AVATAR_AUTH=openwebui).
 *
 * /api/couple/start checks the student's Open WebUI sign-in once; the browser
 * then opens the meeting websocket, which cannot carry that check itself. So
 * the start response hands back a short-lived ticket bound to the session and
 * the student, and the websocket upgrade accepts nothing else:
 *
 *   <sessionId>.<ownerId>.<expiresAtMs>.<hmac>   (base64url pieces)
 *
 * Valid for TICKET_TTL_MS, usable once. The HMAC key is random per process
 * unless AVATAR_TICKET_SECRET is set — the same process mints and checks
 * every ticket, and sessions do not survive a restart anyway.
 */

import { createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { config } from "./config";

export const TICKET_TTL_MS = 60_000;

const key: Buffer = config.deploy.ticketSecret ? Buffer.from(config.deploy.ticketSecret, "utf8") : randomBytes(32);

/** Tickets already used, until they would have expired anyway. */
const used = new Map<string, number>();

const b64 = (s: string) => Buffer.from(s, "utf8").toString("base64url");
const unb64 = (s: string) => Buffer.from(s, "base64url").toString("utf8");
const sign = (payload: string) => createHmac("sha256", key).update(payload).digest("base64url");

export function mintTicket(sessionId: string, ownerId: string, now = Date.now()): string {
  const payload = `${b64(sessionId)}.${b64(ownerId)}.${now + TICKET_TTL_MS}`;
  return `${payload}.${sign(payload)}`;
}

export type TicketCheck =
  | { ok: true; ownerId: string }
  | { ok: false; reason: "missing" | "malformed" | "bad_signature" | "expired" | "wrong_session" | "reused" };

/** Check a ticket for `sessionId`, and burn it on success. */
export function redeemTicket(ticket: string | null, sessionId: string, now = Date.now()): TicketCheck {
  if (!ticket) return { ok: false, reason: "missing" };
  const parts = ticket.split(".");
  if (parts.length !== 4) return { ok: false, reason: "malformed" };
  const [sid, owner, exp, mac] = parts as [string, string, string, string];
  const expected = Buffer.from(sign(`${sid}.${owner}.${exp}`));
  const given = Buffer.from(mac);
  if (given.length !== expected.length || !timingSafeEqual(given, expected)) {
    return { ok: false, reason: "bad_signature" };
  }
  const expiresAt = Number(exp);
  if (!Number.isFinite(expiresAt) || expiresAt <= now) return { ok: false, reason: "expired" };
  if (unb64(sid) !== sessionId) return { ok: false, reason: "wrong_session" };
  for (const [t, until] of used) if (until <= now) used.delete(t);
  if (used.has(ticket)) return { ok: false, reason: "reused" };
  used.set(ticket, expiresAt);
  return { ok: true, ownerId: unb64(owner) };
}
