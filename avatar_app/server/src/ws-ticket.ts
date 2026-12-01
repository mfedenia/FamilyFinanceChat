
import { createHmac, randomBytes, timingSafeEqual } from "node:crypto";

const TICKET_LIFETIME_MS = 2 * 60 * 1000;

interface TicketPayload {
  studentId: string;
  sessionId: string;
  expiresAt: number;
  nonce: string;
}

function ticketSecret(): string {
  const secret = process.env.AVATAR_TICKET_SECRET;

  if (!secret || Buffer.byteLength(secret, "utf8") < 32) {
    throw new Error(
      "AVATAR_TICKET_SECRET must contain at least 32 bytes",
    );
  }

  return secret;
}

function sign(payload: string): Buffer {
  return createHmac("sha256", ticketSecret())
    .update(payload)
    .digest();
}

/**
 * AV3 — Create a short-lived signed ticket for one student's session.
 */
export function issueWebSocketTicket(
  studentId: string,
  sessionId: string,
  now = Date.now(),
): string {
  if (!studentId || !sessionId) {
    throw new Error("Student ID and session ID are required");
  }

  const payload: TicketPayload = {
    studentId,
    sessionId,
    expiresAt: now + TICKET_LIFETIME_MS,
    nonce: randomBytes(16).toString("base64url"),
  };

  const encoded = Buffer.from(JSON.stringify(payload))
    .toString("base64url");

  return `${encoded}.${sign(encoded).toString("base64url")}`;
}

/**
 * AV3 — Reject forged, expired, or mismatched tickets.
 */
export function verifyWebSocketTicket(
  ticket: string | undefined,
  sessionId: string,
  expectedStudentId: string,
  now = Date.now(),
): boolean {
  if (!ticket || ticket.length > 2048) return false;

  const [encoded, signature, ...extra] = ticket.split(".");

  if (
    !encoded ||
    !signature ||
    extra.length > 0 ||
    !/^[A-Za-z0-9_-]+$/.test(encoded) ||
    !/^[A-Za-z0-9_-]+$/.test(signature)
  ) {
    return false;
  }

  const actual = Buffer.from(signature, "base64url");
  const expected = sign(encoded);

  if (
    actual.length !== expected.length ||
    !timingSafeEqual(actual, expected)
  ) {
    return false;
  }

  try {
    const payload = JSON.parse(
      Buffer.from(encoded, "base64url").toString("utf8"),
    ) as Partial<TicketPayload>;

    return (
      payload.studentId === expectedStudentId &&
      payload.sessionId === sessionId &&
      typeof payload.expiresAt === "number" &&
      Number.isFinite(payload.expiresAt) &&
      payload.expiresAt > now &&
      payload.expiresAt <= now + TICKET_LIFETIME_MS &&
      typeof payload.nonce === "string"
    );
  } catch {
    return false;
  }
}

/**
 * Verify ticket signing is configured before starting a
 * billable LiveAvatar session.
 */
export function assertWebSocketTicketConfigured(): void {
  ticketSecret();
}