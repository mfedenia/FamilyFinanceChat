
import assert from "node:assert/strict";
import { before, after, test } from "node:test";
import {
  issueWebSocketTicket,
  verifyWebSocketTicket,
} from "./ws-ticket";

const originalSecret = process.env.AVATAR_TICKET_SECRET;
const NOW = 1_800_000_000_000;

before(() => {
  process.env.AVATAR_TICKET_SECRET =
    "testing-only-secret-at-least-32-bytes-long";
});

after(() => {
  if (originalSecret === undefined) {
    delete process.env.AVATAR_TICKET_SECRET;
  } else {
    process.env.AVATAR_TICKET_SECRET = originalSecret;
  }
});

test("AV3: valid ticket allows the correct student and session", () => {
  const ticket = issueWebSocketTicket("student-123", "session-abc", NOW);

  assert.equal(
    verifyWebSocketTicket(ticket, "session-abc", "student-123", NOW),
    true,
  );
});

test("AV3: ticket cannot be used for another student", () => {
  const ticket = issueWebSocketTicket("student-123", "session-abc", NOW);

  assert.equal(
    verifyWebSocketTicket(ticket, "session-abc", "student-456", NOW),
    false,
  );
});

test("AV3: ticket cannot be used for another session", () => {
  const ticket = issueWebSocketTicket("student-123", "session-abc", NOW);

  assert.equal(
    verifyWebSocketTicket(ticket, "session-xyz", "student-123", NOW),
    false,
  );
});

test("AV3: expired ticket is rejected", () => {
  const ticket = issueWebSocketTicket("student-123", "session-abc", NOW);

  assert.equal(
    verifyWebSocketTicket(ticket, "session-abc", "student-123", NOW + 120_001),
    false,
  );
});

test("AV3: forged ticket is rejected", () => {
  const ticket = issueWebSocketTicket("student-123", "session-abc", NOW);
  const [encoded, signature] = ticket.split(".");

  assert.ok(encoded);
  assert.ok(signature);

  // Change the signed student ID without knowing the signing secret.
  const modifiedPayload = {
    ...JSON.parse(Buffer.from(encoded, "base64url").toString("utf8")),
    studentId: "student-456",
  };

  const forgedPayload = Buffer.from(
    JSON.stringify(modifiedPayload),
  ).toString("base64url");

  assert.equal(
    verifyWebSocketTicket(
      `${forgedPayload}.${signature}`,
      "session-abc",
      "student-456",
      NOW,
    ),
    false,
  );
});

test("AV3: missing or malformed tickets are rejected", () => {
  assert.equal(
    verifyWebSocketTicket(undefined, "session-abc", "student-123", NOW),
    false,
  );

  assert.equal(
    verifyWebSocketTicket("invalid-ticket", "session-abc", "student-123", NOW),
    false,
  );
});
