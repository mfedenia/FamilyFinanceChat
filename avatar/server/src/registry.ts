/**
 * In-memory registry of live sessions, single-use WebSocket tickets, and the
 * idle watchdog that reaps abandoned sessions.
 */

import { randomBytes, timingSafeEqual } from "node:crypto";
import type WebSocket from "ws";
import { config } from "./config";
import { stopSession as stopUpstream } from "./liveavatar";

const WATCHDOG_TICK_MS = 5_000;

export interface LiveSession {
  readonly sessionId: string;
  readonly stopToken: string;
  readonly ownerUserId: string | null;
  /** LiveAvatar session ids to stop upstream on teardown. */
  readonly upstreamIds: string[];
  lastActivityAt: number;
  /** `reason` is recorded with the meeting's transcript. */
  stop(reason?: string): Promise<void>;
  tryAttachFrontend(ws: WebSocket): boolean;
  detachFrontend(ws: WebSocket): void;
  sendMicAudio(audioB64: string): void;
}

const sessions = new Map<string, LiveSession>();
const wsTickets = new Map<string, { sessionId: string; expiresAt: number }>();

export function addSession(session: LiveSession): void {
  sessions.set(session.sessionId, session);
}

export function getSession(sessionId: string): LiveSession | undefined {
  return sessions.get(sessionId);
}

export function activeSessionCount(): number {
  return sessions.size;
}

/**
 * Stop any existing session belonging to the same student before starting a
 * new one. Prevents a student from burning multiple concurrent LiveAvatar
 * streams across tabs while ensuring a crashed/reloaded exam tab never locks
 * them out.
 */
export async function stopUserSessions(ownerUserId: string): Promise<number> {
  const matching = [...sessions.values()].filter((s) => s.ownerUserId === ownerUserId);
  await Promise.all(matching.map((s) => stopSession(s.sessionId, "replaced_by_new_session")));
  return matching.length;
}

/** Mint a short-lived, single-use WebSocket ticket bound to `sessionId`. */
export function mintWsTicket(sessionId: string): string {
  const ticket = randomBytes(24).toString("base64url");
  wsTickets.set(ticket, {
    sessionId,
    expiresAt: Date.now() + config.security.wsTicketTtlMs,
  });
  return ticket;
}

/** Validate and consume a WebSocket ticket. Returns true iff valid & unused. */
export function consumeWsTicket(sessionId: string, ticket: string | null): boolean {
  if (!ticket) return false;
  const entry = wsTickets.get(ticket);
  if (!entry) return false;
  wsTickets.delete(ticket);
  return entry.sessionId === sessionId && entry.expiresAt > Date.now();
}

/** Constant-time comparison for stop_token verification. */
export function verifyStopToken(session: LiveSession, candidate: unknown): boolean {
  if (typeof candidate !== "string" || !candidate) return false;
  const a = Buffer.from(session.stopToken);
  const b = Buffer.from(candidate);
  return a.length === b.length && timingSafeEqual(a, b);
}

/**
 * Tear a session down. Idempotent: the Map delete is the claim, so a browser
 * stop racing the watchdog runs exactly once.
 */
export async function stopSession(sessionId: string, reason: string): Promise<boolean> {
  const session = sessions.get(sessionId);
  if (!session) return false;
  sessions.delete(sessionId);
  // Invalidate any unconsumed tickets for this session.
  for (const [ticket, entry] of wsTickets.entries()) {
    if (entry.sessionId === sessionId) wsTickets.delete(ticket);
  }
  console.log(`[registry] stopping ${sessionId.slice(0, 8)} (${reason}, ${sessions.size} live)`);
  // Legs first, so GPT-Live gets its session.close and the avatar finishes its
  // word rather than being cut off underneath.
  await session.stop(reason).catch((err: unknown) => {
    console.warn(`[registry] session.stop error for ${sessionId.slice(0, 8)}: ${err}`);
  });
  await Promise.all(
    session.upstreamIds.map((id) =>
      stopUpstream(id).catch((err: unknown) => {
        console.warn(`[registry] upstream stop failed for ${id}: ${err}`);
      }),
    ),
  );
  return true;
}

/** Best-effort teardown of everything still live, on process exit. */
export async function stopAll(): Promise<void> {
  await Promise.all([...sessions.keys()].map((id) => stopSession(id, "shutdown")));
}

setInterval(() => {
  const now = Date.now();
  for (const session of sessions.values()) {
    if (now - session.lastActivityAt >= config.security.idleTimeoutMs) {
      void stopSession(session.sessionId, "idle");
    }
  }
  for (const [ticket, entry] of wsTickets.entries()) {
    if (entry.expiresAt <= now) wsTickets.delete(ticket);
  }
}, WATCHDOG_TICK_MS).unref();
