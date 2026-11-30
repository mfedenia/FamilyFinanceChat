
import assert from "node:assert/strict";
import { test } from "node:test";
import { createServer } from "node:http";
import { once } from "node:events";

interface MockChat {
  title?: string;
  models?: string[];
  messages?: Array<{
    id: string;
    role: string;
    content: string;
    parentId: string | null;
  }>;
  history?: {
    currentId?: string | null;
    messages?: Record<string, unknown>;
  };
}

test("B13: create chat, save conversation, prevent duplicates", async (t) => {
  let savedChat: MockChat | undefined;
  let writeCount = 0;

  // Simulate Open WebUI's REST API.
  const server = createServer(async (req, res) => {
    const send = (status: number, data: unknown) => {
      res.writeHead(status, { "Content-Type": "application/json" });
      res.end(JSON.stringify(data));
    };

    if (req.headers.authorization !== "Bearer mock-student-token") {
      send(401, { error: "Unauthorized" });
      return;
    }

    if (req.method === "POST") {
      const chunks: Buffer[] = [];

      for await (const chunk of req) {
        chunks.push(Buffer.from(chunk));
      }

      const body = JSON.parse(
        Buffer.concat(chunks).toString("utf8"),
      ) as { chat: MockChat };

      if (
        req.url === "/api/v1/chats/new" ||
        req.url === "/api/v1/chats/mock-chat-1"
      ) {
        savedChat = body.chat;
        writeCount++;

        send(200, {
          id: "mock-chat-1",
          user_id: "student-123",
          chat: savedChat,
        });
        return;
      }
    }

    if (
      req.method === "GET" &&
      req.url === "/api/v1/chats/mock-chat-1"
    ) {
      send(200, {
        id: "mock-chat-1",
        user_id: "student-123",
        chat: savedChat,
      });
      return;
    }

    send(404, { error: "Not found" });
  });

  server.listen(0, "127.0.0.1");
  await once(server, "listening");

  const address = server.address();
  if (!address || typeof address === "string") {
    throw new Error("Mock server did not start");
  }

  const originalUrl = process.env.OPENWEBUI_BASE_URL;
  process.env.OPENWEBUI_BASE_URL =
    `http://127.0.0.1:${address.port}`;

  t.after(async () => {
    if (originalUrl === undefined) {
      delete process.env.OPENWEBUI_BASE_URL;
    } else {
      process.env.OPENWEBUI_BASE_URL = originalUrl;
    }

    await new Promise<void>((resolve, reject) => {
      server.close((err) => err ? reject(err) : resolve());
    });
  });

  const { createAvatarChat, appendAvatarTurn } =
    await import("./openwebui");

  const student = {
    userId: "student-123",
    token: "mock-student-token",
  };

  // Create the student's chat.
  const chatId = await createAvatarChat(
    student,
    "Avatar practice - FIN602 Family",
  );

  assert.equal(chatId, "mock-chat-1");

  // Save a student question.
  const first = await appendAvatarTurn(student, chatId, {
    id: "turn-1",
    role: "user",
    text: "What are your financial goals?",
    done: true,
  });

  // Save the avatar's answer.
  const second = await appendAvatarTurn(student, chatId, {
    id: "turn-2",
    role: "assistant",
    text: "We want to save for retirement.",
    done: true,
  });

  assert.equal(first, true);
  assert.equal(second, true);

  // Repeating a completed turn must not create a duplicate.
  const duplicate = await appendAvatarTurn(student, chatId, {
    id: "turn-2",
    role: "assistant",
    text: "We want to save for retirement.",
    done: true,
  });

  assert.equal(duplicate, false);

  // Verify saved message order and content.
  assert.deepEqual(
    savedChat?.messages?.map((m) => [m.role, m.content]),
    [
      ["user", "What are your financial goals?"],
      ["assistant", "We want to save for retirement."],
    ],
  );

  assert.equal(
    Object.keys(savedChat?.history?.messages ?? {}).length,
    2,
  );

  // One chat creation + two message updates.
  assert.equal(writeCount, 3);

  console.log("B13 integration: chat and both turns saved");
});
