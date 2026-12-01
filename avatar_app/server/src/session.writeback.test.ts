
import assert from "node:assert/strict";
import { test } from "node:test";
import { Session } from "./session";
import type { Turn } from "../../shared/messages";

/**
 * Create a lightweight Session test object without starting
 * GPT-Live, LiveAvatar, or any network connections.
 */
function makeSession(persistTurn?: (turn: Turn) => Promise<void>) {
  const session = Object.assign(Object.create(Session.prototype), {
    options: { persistTurn },
    turnWriteQueue: Promise.resolve(),
    emit: () => {},
    log: () => {},
  }) as Session;

  return {
    session,
    flush: async () => {
      await (
        session as unknown as { turnWriteQueue: Promise<void> }
      ).turnWriteQueue;
    },
  };
}

test("B13: only finalized transcript turns are saved", async () => {
  const saved: string[] = [];

  const { session, flush } = makeSession(async (turn) => {
    saved.push(turn.text);
  });

  session.onTurn({
    id: "turn-1",
    role: "user",
    text: "Partial question",
    done: false,
  });

  session.onTurn({
    id: "turn-1",
    role: "user",
    text: "What are your financial goals?",
    done: true,
  });

  await flush();

  assert.deepEqual(saved, ["What are your financial goals?"]);
});

test("B13: completed turns are saved in order", async () => {
  const saved: string[] = [];

  const { session, flush } = makeSession(async (turn) => {
    if (turn.id === "turn-1") {
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    saved.push(turn.id);
  });

  session.onTurn({
    id: "turn-1",
    role: "user",
    text: "What is your retirement goal?",
    done: true,
  });

  session.onTurn({
    id: "turn-2",
    role: "assistant",
    text: "I want to retire at 65.",
    done: true,
  });

  await flush();

  assert.deepEqual(saved, ["turn-1", "turn-2"]);
});

test("B13: a failed write does not block later turns", async () => {
  const saved: string[] = [];

  const { session, flush } = makeSession(async (turn) => {
    if (turn.id === "turn-1") {
      throw new Error("Simulated API failure");
    }
    saved.push(turn.id);
  });

  session.onTurn({
    id: "turn-1",
    role: "user",
    text: "First question",
    done: true,
  });

  session.onTurn({
    id: "turn-2",
    role: "assistant",
    text: "Second response",
    done: true,
  });

  await flush();

  assert.deepEqual(saved, ["turn-2"]);
});

test("B13: sessions without persistence still work", async () => {
  const { session, flush } = makeSession();

  session.onTurn({
    id: "turn-1",
    role: "user",
    text: "Hello",
    done: true,
  });

  await flush();
});


test("B13: session shutdown waits for pending transcript writes", async () => {
  let finishWrite: () => void = () => {};

  const pendingWrite = new Promise<void>((resolve) => {
    finishWrite = resolve;
  });

  let mediaClosed = false;

  // Create a lightweight Session without connecting to LiveAvatar.
  const session = Object.create(Session.prototype) as Session;

  Object.assign(session, {
    bridge: {
      close: async () => {},
    },
    media: {
      close: () => {
        mediaClosed = true;
      },
    },
    frontend: null,
    turnWriteQueue: pendingWrite,
  });

  let fullyStopped = false;

  const stopping = session.stop().then(() => {
    fullyStopped = true;
  });

  // Allow the asynchronous shutdown to proceed.
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.equal(mediaClosed, true);
  assert.equal(fullyStopped, false);

  // Simulate the last transcript write finishing.
  finishWrite();

  await stopping;

  assert.equal(fullyStopped, true);
});
