
import assert from "node:assert/strict";
import { test } from "node:test";

// Configure a fake Open WebUI address before loading the module.
process.env.OPENWEBUI_BASE_URL = "http://openwebui.test";

const { createAvatarChat, appendAvatarTurn, verifyStudentToken, verifyStudentFromCookie } =
  await import("./openwebui");

const student = {
  userId: "student-123",
  token: "test-token",
};

test("B13: create chat, save turns, and prevent duplicates", async () => {
  const originalFetch = globalThis.fetch;
  let savedChat: any = null;

  globalThis.fetch = async (input, init) => {
    const url = new URL(String(input));
    const method = init?.method ?? "GET";

    if (url.pathname === "/api/v1/chats/new" && method === "POST") {
      const body = JSON.parse(String(init?.body));
      savedChat = {
        id: "chat-123",
        user_id: student.userId,
        chat: body.chat,
      };
      return Response.json(savedChat);
    }

    if (url.pathname === "/api/v1/chats/chat-123") {
      if (method === "GET") {
        return Response.json(savedChat);
      }

      if (method === "POST") {
        const body = JSON.parse(String(init?.body));
        savedChat.chat = body.chat;
        return Response.json(savedChat);
      }
    }

    return new Response("Not found", { status: 404 });
  };

  try {
    const chatId = await createAvatarChat(student, "B13 Test");
    assert.equal(chatId, "chat-123");

    const userTurn = {
      id: "turn-1",
      role: "user" as const,
      text: "What are your financial goals?",
      done: true,
    };

    const assistantTurn = {
      id: "turn-2",
      role: "assistant" as const,
      text: "I want to save for retirement.",
      done: true,
    };

    assert.equal(
      await appendAvatarTurn(student, chatId, userTurn),
      true,
    );

    assert.equal(
      await appendAvatarTurn(student, chatId, assistantTurn),
      true,
    );

    // Repeated transcript events should not create duplicates.
    assert.equal(
      await appendAvatarTurn(student, chatId, userTurn),
      false,
    );

    assert.equal(savedChat.chat.messages.length, 2);
    assert.equal(savedChat.chat.messages[0].role, "user");
    assert.equal(savedChat.chat.messages[1].role, "assistant");

    // Prevent another student from changing this chat.
    await assert.rejects(
      appendAvatarTurn(
        { userId: "different-student", token: "test-token" },
        chatId,
        {
          id: "turn-3",
          role: "user",
          text: "Unauthorized message",
          done: true,
        },
      ),
      /does not belong/,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});


test("AV3: verify student login and reject unauthorized users", async () => {
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const url = new URL(String(input));
    assert.equal(url.pathname, "/api/v1/auths/");

    const token = new Headers(init?.headers).get("Authorization");

    if (token === "Bearer valid-student-token") {
      return Response.json({
        id: "student-123",
        name: "Test Student",
        role: "user",
      });
    }

    if (token === "Bearer admin-token") {
      return Response.json({
        id: "admin-123",
        name: "Admin",
        role: "admin",
      });
    }

    return new Response("Unauthorized", { status: 401 });
  };

  try {
    // Valid student login
    const student = await verifyStudentToken("valid-student-token");
    assert.equal(student.userId, "student-123");
    assert.equal(student.name, "Test Student");

    // Missing token
    await assert.rejects(
      verifyStudentToken(""),
      /Student login is required/,
    );

    // Invalid or expired token
    await assert.rejects(
      verifyStudentToken("invalid-token"),
      /returned 401/,
    );

    // Administrator accounts are not student accounts
    await assert.rejects(
      verifyStudentToken("admin-token"),
      /A student account is required/,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});


test("AV3: authenticate student using Open WebUI cookie", async () => {
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (_input, init) => {
    const auth = new Headers(init?.headers)
      .get("Authorization");

    assert.equal(auth, "Bearer test-student-token");

    return Response.json({
      id: "student-123",
      name: "Test Student",
      role: "user",
    });
  };

  try {
    const student = await verifyStudentFromCookie(
      "other=value; token=test-student-token",
    );

    assert.equal(student.userId, "student-123");
    assert.equal(student.token, "test-student-token");

    await assert.rejects(
      verifyStudentFromCookie(undefined),
      /Student login is required/,
    );

    await assert.rejects(
      verifyStudentFromCookie("other=value"),
      /Student login is required/,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});
