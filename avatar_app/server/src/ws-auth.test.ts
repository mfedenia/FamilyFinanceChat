
import assert from "node:assert/strict";
import { after, test } from "node:test";
import { authorizeWebSocket } from "./ws-auth";
import { issueWebSocketTicket } from "./ws-ticket";

const originalSecret = process.env.AVATAR_TICKET_SECRET;

process.env.AVATAR_TICKET_SECRET = "unit-test-".repeat(4);

after(() => {
  if (originalSecret === undefined) {
    delete process.env.AVATAR_TICKET_SECRET;
  } else {
    process.env.AVATAR_TICKET_SECRET = originalSecret;
  }
});

// Fake session — no LiveAvatar connection needed.
const session = {
  sessionId: "session-abc",
  studentId: "student-123",
};

const findSession = (id: string) =>
  id === session.sessionId ? session : undefined;

test("AV3: correct ticket authorizes WebSocket", () => {
  const ticket = issueWebSocketTicket(
    "student-123",
    "session-abc",
  );

  const result = authorizeWebSocket(
    `/ws/session-abc?ticket=${ticket}`,
    findSession,
  );

  assert.equal(result.status, 200);

  if (result.status === 200) {
    assert.equal(result.session.studentId, "student-123");
  }
});

test("AV3: missing ticket is rejected", () => {
  const result = authorizeWebSocket(
    "/ws/session-abc",
    findSession,
  );

  assert.equal(result.status, 401);
});

test("AV3: another student's ticket is rejected", () => {
  const ticket = issueWebSocketTicket(
    "student-456",
    "session-abc",
  );

  const result = authorizeWebSocket(
    `/ws/session-abc?ticket=${ticket}`,
    findSession,
  );

  assert.equal(result.status, 401);
});

test("AV3: ticket for another session is rejected", () => {
  const ticket = issueWebSocketTicket(
    "student-123",
    "session-other",
  );

  const result = authorizeWebSocket(
    `/ws/session-abc?ticket=${ticket}`,
    findSession,
  );

  assert.equal(result.status, 401);
});

test("AV3: unknown sessions are rejected", () => {
  const result = authorizeWebSocket(
    "/ws/session-unknown",
    findSession,
  );

  assert.equal(result.status, 404);
});

test("AV3: expired WebSocket tickets are rejected", () => {
  const ticket = issueWebSocketTicket(
    "student-123",
    "session-abc",
    Date.now() - 120_001,
  );

  const result = authorizeWebSocket(
    `/ws/session-abc?ticket=${ticket}`,
    findSession,
  );

  assert.equal(result.status, 401);
});
