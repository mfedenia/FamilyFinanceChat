/**
 * Production & exam-robustness tests:
 *  - Dynamic scenario resolution from arbitrary Open WebUI presets:
 *      Tier 1 (explicit meta.avatar_config),
 *      Tier 2 (auto-extraction + SHA-256 caching),
 *      Tier 3 (fail-safe single-avatar fallback when extractor fails).
 *  - 1-character and 3-character sessions + write-back retry on transient 500s.
 *  - Exam security guardrails:
 *      401 without valid student sign-in,
 *      403 when student lacks access to a hidden exam model,
 *      single-use WebSocket ticket validation + replay rejection,
 *      stop_token enforcement on /api/session/stop,
 *      per-student session replacement,
 *      503 when MAX_CONCURRENT_SESSIONS is reached.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer, type IncomingMessage } from "node:http";
import { once } from "node:events";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import WebSocket from "ws";

process.env.OPENAI_API_KEY ??= "test-only";
process.env.LIVEAVATAR_API_KEY ??= "test-only";

const { config } = await import("../src/config");
const { loadScenario, clearScenarioCache } = await import("../src/scenario");
const { CoupleSession, namedSpeaker } = await import("../src/couple");
const { createAppServer } = await import("../src/index");
const { stopAll, activeSessionCount, mintWsTicket, consumeWsTicket } = await import("../src/registry");

const readBody = async (req: IncomingMessage) => {
  let s = "";
  for await (const c of req) s += c;
  return s ? JSON.parse(s) : null;
};

async function startFakeOpenWebUI(opts: { failFirstChatSave?: boolean; initialChats?: Record<string, any> } = {}) {
  let chatSaveAttempts = 0;
  let chatUpdateAttempts = 0;
  const chats: any[] = [];
  const chatsById = new Map<string, any>(Object.entries(opts.initialChats ?? {}));
  const server = createServer(async (req, res) => {
    const url = new URL(req.url!, "http://x");
    const b = req.method === "POST" ? await readBody(req) : null;
    const send = (status: number, data: unknown) => {
      res.writeHead(status, { "content-type": "application/json" });
      res.end(JSON.stringify(data));
    };
    const auth = String(req.headers.authorization ?? "");
    const p = url.pathname;

    if (p === "/api/v1/auths/") {
      if (auth === "Bearer api-key") return send(403, { detail: "Browser session required" });
      if (auth === "Bearer student-1") return send(200, { id: "u-1", name: "Alice", email: "alice@wisc.edu", role: "user" });
      if (auth === "Bearer student-2") return send(200, { id: "u-2", name: "Bob", email: "bob@wisc.edu", role: "user" });
      return send(401, { detail: "Not authenticated" });
    }

    if (p === "/api/models") {
      // Students can see exam-solo and exam-trio, but NOT hidden-final-exam.
      if (auth === "Bearer student-1" || auth === "Bearer student-2" || auth === "Bearer api-key") {
        return send(200, { data: [{ id: "exam-solo" }, { id: "exam-trio" }, { id: "exam-auto" }] });
      }
      return send(401, { detail: "Unauthorized" });
    }

    if (p === "/api/v1/models/model") {
      const id = url.searchParams.get("id");
      if (id === "exam-solo") {
        return send(200, {
          id,
          name: "Dr. Elena Vance",
          params: { system: "You are Dr. Elena Vance, a 45-year-old surgeon seeking retirement advice." },
          meta: {
            knowledge: [{ id: "kb-vance", type: "collection", name: "Vance Case" }],
            avatar_config: {
              title: "Dr. Elena Vance",
              characters: [
                { id: "elena", name: "Elena", fullName: "Dr. Elena Vance", role: "client", gender: "female", topics: "all" },
              ],
            },
          },
        });
      }
      if (id === "exam-trio") {
        return send(200, {
          id,
          name: "The Chen Family",
          params: { system: "You are Mei, David, and their daughter Chloe discussing college and retirement." },
          meta: {
            avatar_config: {
              title: "The Chen Family",
              sharedTopics: "college funding, retirement",
              characters: [
                { id: "mei", name: "Mei", role: "mother", gender: "female", topics: "business income" },
                { id: "david", name: "David", role: "father", gender: "male", topics: "401k and mortgage" },
                { id: "chloe", name: "Chloe", role: "daughter", gender: "female", aliases: ["Chloe", "Coco"], topics: "college tuition" },
              ],
            },
          },
        });
      }
      if (id === "exam-auto") {
        return send(200, {
          id,
          name: "The Rivera Couple",
          params: { system: "You are Carlos (58) and Sofia (56) Rivera meeting a financial adviser about selling their bakery." },
          meta: {},
        });
      }
      if (id === "hidden-final-exam") {
        // Admin key can read it; students get 403.
        if (auth !== "Bearer admin-key") return send(403, { detail: "Forbidden" });
        return send(200, {
          id,
          name: "Secret Final Exam",
          params: { system: "Top secret final exam case." },
          meta: {},
        });
      }
      return send(404, { detail: "Not found" });
    }

    if (p === "/api/v1/knowledge/kb-vance/files") {
      return send(200, { items: [{ id: "f-vance", filename: "vance-case.md" }], total: 1 });
    }
    if (p === "/api/v1/files/f-vance/data/content") {
      return send(200, { content: "Elena's 403(b) balance is $480,000." });
    }
    if (p === "/api/v1/chats/new") {
      chatSaveAttempts += 1;
      if (opts.failFirstChatSave && chatSaveAttempts === 1) {
        return send(503, { detail: "Temporary database busy" });
      }
      const id = `chat-${chats.length + 1}`;
      chats.push(b.chat);
      chatsById.set(id, b.chat);
      return send(200, { id, title: b.chat.title });
    }
    const chatMatch = /^\/api\/v1\/chats\/([^/]+)$/.exec(p);
    if (chatMatch) {
      const id = decodeURIComponent(chatMatch[1]!);
      if (req.method === "GET") {
        const existing = chatsById.get(id);
        if (!existing) return send(404, { detail: "Chat not found" });
        return send(200, { id, chat: existing });
      }
      if (req.method === "POST") {
        chatUpdateAttempts += 1;
        chatsById.set(id, b.chat);
        return send(200, { id, chat: b.chat });
      }
    }
    if (/^\/api\/v1\/chats\/[^/]+\/tags$/.test(p)) return send(200, []);
    return send(404, { detail: "not found" });
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return {
    server,
    chats,
    chatsById,
    getChatSaveAttempts: () => chatSaveAttempts,
    getChatUpdateAttempts: () => chatUpdateAttempts,
    url: `http://127.0.0.1:${(server.address() as any).port}`,
  };
}

async function startFakeExtractor(mode: "ok" | "fail") {
  let calls = 0;
  const server = createServer(async (req, res) => {
    calls += 1;
    await readBody(req);
    if (mode === "fail") {
      res.writeHead(500, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: "upstream outage" }));
      return;
    }
    res.writeHead(200, { "content-type": "application/json" });
    res.end(
      JSON.stringify({
        output: [
          {
            type: "message",
            content: [
              {
                type: "output_text",
                text: JSON.stringify({
                  title: "The Rivera Couple",
                  sharedTopics: "selling the bakery, retirement",
                  characters: [
                    {
                      id: "carlos",
                      name: "Carlos",
                      fullName: "Carlos Rivera",
                      role: "husband",
                      gender: "male",
                      aliases: ["Carlos"],
                      topics: "bakery operations, business valuation",
                      greeting: "Say hello as Carlos and introduce Sofia.",
                      persona: "You are Carlos Rivera (58).",
                    },
                    {
                      id: "sofia",
                      name: "Sofia",
                      fullName: "Sofia Rivera",
                      role: "wife",
                      gender: "female",
                      aliases: ["Sofia"],
                      topics: "healthcare, retirement timeline",
                      greeting: "",
                      persona: "You are Sofia Rivera (56).",
                    },
                  ],
                }),
              },
            ],
          },
        ],
      }),
    );
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return {
    server,
    getCalls: () => calls,
    url: `http://127.0.0.1:${(server.address() as any).port}/v1/responses`,
  };
}

test("scenario resolution: Tier 1 explicit config, Tier 2 auto-extract + cache, Tier 3 fail-safe fallback", async () => {
  const owui = await startFakeOpenWebUI();
  const extractorOk = await startFakeExtractor("ok");
  const extractorFail = await startFakeExtractor("fail");
  clearScenarioCache();
  try {
    Object.assign(config.openwebui, { baseUrl: owui.url, apiKey: "admin-key", tonyModel: "", antonellaModel: "" });

    // Tier 1: explicit 1-character scenario + attached Open WebUI knowledge
    const solo = await loadScenario("exam-solo");
    assert.equal(solo.title, "Dr. Elena Vance");
    assert.equal(solo.characters.length, 1);
    assert.equal(solo.characters[0]!.id, "elena");
    assert.deepEqual(solo.characters[0]!.knowledge.collections, ["kb-vance"]);
    assert.match(solo.characters[0]!.knowledge.text, /480,000/);

    // Tier 1: explicit 3-character scenario (when maxCharactersPerSession allows 3) + alias matching
    const prevMax = config.security.maxCharactersPerSession;
    config.security.maxCharactersPerSession = 3;
    const trio = await loadScenario("exam-trio");
    config.security.maxCharactersPerSession = prevMax;
    assert.equal(trio.characters.length, 3);
    assert.equal(namedSpeaker("Coco, what do you think about college?", trio.characters), "chloe");
    assert.equal(namedSpeaker("David, and your 401k?", trio.characters), "david");

    // Tier 2: LLM auto-extraction + cache hit on second load
    config.gptlive.responsesUrl = extractorOk.url;
    const auto1 = await loadScenario("exam-auto");
    assert.equal(auto1.title, "The Rivera Couple");
    assert.deepEqual(auto1.characters.map((c) => c.id), ["carlos", "sofia"]);
    assert.equal(extractorOk.getCalls(), 1);
    const auto2 = await loadScenario("exam-auto");
    assert.equal(auto2.characters.length, 2);
    assert.equal(extractorOk.getCalls(), 1, "second load must hit cache");

    // Tier 3: fail-safe fallback when extractor fails (exam NEVER fails to start)
    clearScenarioCache();
    config.gptlive.responsesUrl = extractorFail.url;
    const fallback = await loadScenario("exam-auto");
    assert.equal(fallback.characters.length, 1);
    assert.equal(fallback.title, "The Rivera Couple");
    assert.match(fallback.source, /single-avatar fallback/);
  } finally {
    owui.server.close();
    extractorOk.server.close();
    extractorFail.server.close();
  }
});

test("single-speaker session + Open WebUI chat write-back retry on transient 503", async () => {
  const owui = await startFakeOpenWebUI({ failFirstChatSave: true });
  const dir = mkdtempSync(join(tmpdir(), "exam-solo-"));
  try {
    Object.assign(config.openwebui, { baseUrl: owui.url, apiKey: "admin-key", tonyModel: "", antonellaModel: "" });
    config.transcripts.dir = dir;
    const solo = await loadScenario("exam-solo");
    const fakeUp = { sessionId: "up-1", livekitUrl: "wss://lk", livekitClientToken: "tok", wsUrl: "ws://127.0.0.1:9" };
    const session = new CoupleSession(
      solo,
      { elena: fakeUp },
      () => {},
      { token: "student-1", user: { id: "u-1", name: "Alice", email: "alice@wisc.edu" } },
    );
    session.log = () => {};
    session.emit = () => {};

    const elena = session.participants.elena!;
    session.onAdviserStarted(elena);
    session.onParticipantTurn(elena, { id: "u1", role: "user", text: "What are your retirement goals?", done: true });
    session.onParticipantTurn(elena, { id: "a1", role: "assistant", text: "I want to retire at 60.", done: true });

    await session.stop("client_stop");
    assert.equal(owui.getChatSaveAttempts(), 2, "should retry once after 503 and succeed");
    assert.equal(session.openWebUIChatId, "chat-1");
    assert.match(owui.chats[0].title, /^\[Avatar\] Dr\. Elena Vance — /);
    assert.deepEqual(owui.chats[0].models, ["exam-solo"]);
  } finally {
    owui.server.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("exam security: auth (401), model access (403), single-use WS ticket, stop_token (403), per-user replacement, capacity (503)", async () => {
  const owui = await startFakeOpenWebUI();
  let upstreamCounter = 0;
  const app = createAppServer({
    startUpstream: async () => ({
      sessionId: `up-${++upstreamCounter}`,
      livekitUrl: "wss://lk.example",
      livekitClientToken: "lk-tok",
      wsUrl: "ws://127.0.0.1:9",
    }),
    stopUpstream: async () => {},
  });
  app.listen(0, "127.0.0.1");
  await once(app, "listening");
  const port = (app.address() as any).port;
  const base = `http://127.0.0.1:${port}`;

  const prevSecurity = { ...config.security };
  const prevOpenWebUI = { ...config.openwebui };
  try {
    Object.assign(config.openwebui, {
      baseUrl: owui.url,
      apiKey: "admin-key",
      tonyModel: "",
      antonellaModel: "",
      studentToken: "student-1",
    });
    Object.assign(config.security, {
      requireAuth: true,
      enforceModelAccess: true,
      maxConcurrentSessions: 1,
    });

    // 1. Unauthenticated start → 401
    const r401 = await fetch(`${base}/api/couple/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "exam-solo" }),
    });
    assert.equal(r401.status, 401);
    const apiKeyStart = await fetch(`${base}/api/couple/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "exam-solo", openwebui_token: "api-key" }),
    });
    assert.equal(apiKeyStart.status, 401);
    assert.equal(upstreamCounter, 0);

    // 2. Authenticated student requesting hidden exam model → 403
    const r403 = await fetch(`${base}/api/couple/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "hidden-final-exam", openwebui_token: "student-1" }),
    });
    assert.equal(r403.status, 403);

    // 3. Authorized student starts exam-solo → 201
    const r201 = await fetch(`${base}/api/couple/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "exam-solo", openwebui_token: "student-1" }),
    });
    assert.equal(r201.status, 201);
    const started = (await r201.json()) as any;
    assert.equal(started.model_id, "exam-solo");
    assert.equal(started.characters.length, 1);
    assert.ok(started.stop_token);
    assert.match(started.ws_path, /^\/ws\/.+\?ticket=/);

    const sessionId = started.session_id;
    assert.equal(consumeWsTicket(sessionId, "invalid-ticket"), false);
    assert.equal(consumeWsTicket("another-session", mintWsTicket(sessionId)), false);
    const singleUseTicket = mintWsTicket(sessionId);
    assert.equal(consumeWsTicket(sessionId, singleUseTicket), true);
    assert.equal(consumeWsTicket(sessionId, singleUseTicket), false);
    const ticketTtl = config.security.wsTicketTtlMs;
    config.security.wsTicketTtlMs = 0;
    const expiredTicket = mintWsTicket(sessionId);
    config.security.wsTicketTtlMs = ticketTtl;
    assert.equal(consumeWsTicket(sessionId, expiredTicket), false);

    // 4. Healthz reports 1 live session
    const hz = (await (await fetch(`${base}/healthz`)).json()) as any;
    assert.equal(hz.ok, true);
    assert.equal(hz.live_sessions, 1);

    // 5. Different student hits MAX_CONCURRENT_SESSIONS=1 → 503
    const r503 = await fetch(`${base}/api/couple/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "exam-solo", openwebui_token: "student-2" }),
    });
    assert.equal(r503.status, 503);

    // 6. WebSocket without ticket → rejected (401)
    await assert.rejects(
      new Promise<void>((resolve, reject) => {
        const ws = new WebSocket(`ws://127.0.0.1:${port}/ws/${started.session_id}`);
        ws.on("open", () => { ws.close(); resolve(); });
        ws.on("error", reject);
      }),
      /401/,
    );

    // 7. Stop with wrong stop_token → 403
    const badStop = await fetch(`${base}/api/session/stop`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: started.session_id, stop_token: "wrong-token" }),
    });
    assert.equal(badStop.status, 403);

    // 8. Same student starting a new session cleanly replaces their old one → 201
    const rReplace = await fetch(`${base}/api/couple/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "exam-solo", openwebui_token: "student-1" }),
    });
    assert.equal(rReplace.status, 201);
    const replaced = (await rReplace.json()) as any;
    assert.notEqual(replaced.session_id, started.session_id);
    assert.equal(activeSessionCount(), 1);

    // 9. Valid stop_token tears down session → 200
    const goodStop = await fetch(`${base}/api/session/stop`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: replaced.session_id, stop_token: replaced.stop_token }),
    });
    assert.equal(goodStop.status, 200);
    assert.equal(activeSessionCount(), 0);
  } finally {
    Object.assign(config.security, prevSecurity);
    Object.assign(config.openwebui, prevOpenWebUI);
    await stopAll();
    app.close();
    owui.server.close();
  }
});

test("syncAvatarSuggestionPrompts: adds one-click starter prompt to avatar-enabled models idempotently", async () => {
  const { syncAvatarSuggestionPrompts } = await import("../src/openwebui");
  const models: Record<string, any> = {
    "exam-2026": {
      id: "exam-2026",
      base_model_id: "gpt-5.4-mini",
      name: "Exam 2026",
      params: { system: "You are a client." },
      access_grants: [{ principal_type: "user", principal_id: "*", permission: "read" }],
      is_active: true,
      meta: {
        filterIds: ["avatar_banner"],
        actionIds: ["talk_with_avatar"],
        knowledge: [{ id: "kb-1", type: "collection" }],
        suggestion_prompts: [{ title: ["Ask a question"], content: "Hello!" }],
      },
    },
    "already-has": {
      id: "already-has",
      base_model_id: "gpt-5.4-mini",
      name: "The Beckhams",
      params: { system: "Beckhams." },
      access_grants: [],
      is_active: true,
      meta: {
        filterIds: ["avatar_banner"],
        suggestion_prompts: [{ title: ["Talk"], content: "Talk to Tony & Antonella face to face" }],
      },
    },
    "plain-text": {
      id: "plain-text",
      base_model_id: "gpt-5.4-mini",
      name: "Plain Model",
      params: { system: "Text only." },
      access_grants: [],
      is_active: true,
      meta: {},
    },
  };
  let updates = 0;
  const server = createServer(async (req, res) => {
    const url = new URL(req.url!, "http://x");
    const b = req.method === "POST" ? await readBody(req) : null;
    const send = (status: number, data: unknown) => {
      res.writeHead(status, { "content-type": "application/json" });
      res.end(JSON.stringify(data));
    };
    if (url.pathname === "/api/v1/models/list") return send(200, { items: Object.values(models) });
    if (url.pathname === "/api/v1/models/model") {
      const m = models[url.searchParams.get("id") ?? ""];
      return m ? send(200, m) : send(404, {});
    }
    if (url.pathname === "/api/v1/models/model/update") {
      updates += 1;
      models[b.id] = b;
      return send(200, b);
    }
    if (url.pathname === "/api/models") return send(200, { data: Object.values(models) });
    return send(404, {});
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  try {
    Object.assign(config.openwebui, {
      baseUrl: `http://127.0.0.1:${(server.address() as any).port}`,
      apiKey: "admin-key",
    });
    const first = await syncAvatarSuggestionPrompts();
    assert.deepEqual(first, ["exam-2026"]);
    assert.equal(updates, 1);
    const updated = models["exam-2026"];
    assert.equal(updated.meta.suggestion_prompts.length, 2);
    assert.equal(updated.meta.suggestion_prompts[0].content, "Start face-to-face avatar meeting");
    assert.match(updated.meta.suggestion_prompts[0].title[0], /Talk to Exam 2026 face to face/);
    assert.equal(updated.meta.suggestion_prompts[1].content, "Hello!");
    assert.equal(updated.params.system, "You are a client.");
    assert.deepEqual(updated.meta.knowledge, [{ id: "kb-1", type: "collection" }]);
    assert.equal(models["plain-text"].meta.suggestion_prompts, undefined);

    // Second run is a no-op (idempotent).
    const second = await syncAvatarSuggestionPrompts();
    assert.deepEqual(second, []);
    assert.equal(updates, 1);
  } finally {
    server.close();
  }
});

test("B13 incremental saving: persists completed turns to Open WebUI and local disk before stop (crash recovery)", async () => {
  const owui = await startFakeOpenWebUI();
  const dir = mkdtempSync(join(tmpdir(), "exam-incremental-"));
  try {
    Object.assign(config.openwebui, { baseUrl: owui.url, apiKey: "admin-key", tonyModel: "", antonellaModel: "" });
    config.transcripts.dir = dir;
    const solo = await loadScenario("exam-solo");
    const fakeUp = { sessionId: "up-inc-1", livekitUrl: "wss://lk", livekitClientToken: "tok", wsUrl: "ws://127.0.0.1:9" };
    const session = new CoupleSession(
      solo,
      { elena: fakeUp },
      () => {},
      { token: "student-1", user: { id: "u-1", name: "Alice", email: "alice@wisc.edu" } },
    );
    session.log = () => {};
    session.emit = () => {};

    const elena = session.participants.elena!;

    // Streaming (incomplete) turn must NOT trigger a premature Open WebUI save.
    session.onParticipantTurn(elena, { id: "u1", role: "user", text: "What are your", done: false });
    await session.waitForCheckpoints();
    assert.equal(owui.getChatSaveAttempts(), 0, "incomplete turn should not create chat");
    assert.equal(readdirSync(dir).length, 0, "incomplete turn should not write local checkpoint");

    // First completed turn creates Open WebUI chat + writes local JSON checkpoint.
    session.onParticipantTurn(elena, { id: "u1", role: "user", text: "What are your retirement goals?", done: true });
    await session.waitForCheckpoints();
    assert.equal(owui.getChatSaveAttempts(), 1, "first completed turn creates chat");
    assert.equal(session.openWebUIChatId, "chat-1");
    assert.equal(owui.chatsById.get("chat-1").messages.length, 1);
    assert.equal(owui.chatsById.get("chat-1").messages[0].content, "What are your retirement goals?");

    const filesAfterTurn1 = readdirSync(dir).filter((f) => f.endsWith(".json"));
    assert.equal(filesAfterTurn1.length, 1);
    const snap1 = JSON.parse(readFileSync(join(dir, filesAfterTurn1[0]!), "utf8"));
    assert.equal(snap1.end_reason, "in_progress");
    assert.equal(snap1.openwebui_chat_id, "chat-1");
    assert.equal(snap1.turns.length, 1);

    // Second completed turn updates the SAME Open WebUI chat in place (no duplicate chat or duplicate messages).
    session.onParticipantTurn(elena, { id: "a1", role: "assistant", text: "I want to retire at 60.", done: true });
    await session.waitForCheckpoints();
    assert.equal(owui.getChatSaveAttempts(), 1, "must not create a second chat");
    assert.equal(owui.getChatUpdateAttempts(), 1, "should update chat-1 in place");
    const chatAfterTurn2 = owui.chatsById.get("chat-1");
    assert.equal(chatAfterTurn2.messages.length, 2);
    assert.equal(chatAfterTurn2.messages[0].role, "user");
    assert.equal(chatAfterTurn2.messages[1].role, "assistant");
    assert.equal(chatAfterTurn2.messages[1].content, "Elena: I want to retire at 60.");

    // Local checkpoint is overwritten atomically at the same path (still 1 file, now 2 turns).
    const filesAfterTurn2 = readdirSync(dir).filter((f) => f.endsWith(".json"));
    assert.equal(filesAfterTurn2.length, 1);
    const snap2 = JSON.parse(readFileSync(join(dir, filesAfterTurn2[0]!), "utf8"));
    assert.equal(snap2.end_reason, "in_progress");
    assert.equal(snap2.turns.length, 2);

    // Final stop flushes any new turn and marks the local file with the final end_reason.
    session.onParticipantTurn(elena, { id: "u2", role: "user", text: "How much have you saved so far?", done: false });
    await session.stop("client_stop");
    assert.equal(owui.getChatSaveAttempts(), 1);
    assert.equal(owui.chatsById.get("chat-1").messages.length, 3, "final stop should include partial last turn");
    const snapFinal = JSON.parse(readFileSync(join(dir, filesAfterTurn2[0]!), "utf8"));
    assert.equal(snapFinal.end_reason, "client_stop");
    assert.equal(snapFinal.turns.length, 3);
  } finally {
    owui.server.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("B13 incremental saving into an existing Open WebUI chat preserves prior messages without duplication", async () => {
  const existingChat = {
    title: "Existing Advising Chat",
    models: ["exam-solo"],
    history: {
      currentId: "m-2",
      messages: {
        "m-1": { id: "m-1", parentId: null, childrenIds: ["m-2"], role: "user", content: "Prior question", timestamp: 1000 },
        "m-2": { id: "m-2", parentId: "m-1", childrenIds: [], role: "assistant", content: "Prior answer", timestamp: 1001 },
      },
    },
    messages: [
      { id: "m-1", parentId: null, childrenIds: ["m-2"], role: "user", content: "Prior question", timestamp: 1000 },
      { id: "m-2", parentId: "m-1", childrenIds: [], role: "assistant", content: "Prior answer", timestamp: 1001 },
    ],
  };
  const owui = await startFakeOpenWebUI({ initialChats: { "existing-42": existingChat } });
  const dir = mkdtempSync(join(tmpdir(), "exam-incremental-existing-"));
  try {
    Object.assign(config.openwebui, { baseUrl: owui.url, apiKey: "admin-key", tonyModel: "", antonellaModel: "" });
    config.transcripts.dir = dir;
    const solo = await loadScenario("exam-solo");
    const fakeUp = { sessionId: "up-inc-2", livekitUrl: "wss://lk", livekitClientToken: "tok", wsUrl: "ws://127.0.0.1:9" };
    const session = new CoupleSession(
      solo,
      { elena: fakeUp },
      () => {},
      { token: "student-1", user: { id: "u-1", name: "Alice", email: "alice@wisc.edu" } },
      "existing-42",
    );
    session.log = () => {};
    session.emit = () => {};

    const elena = session.participants.elena!;

    // Turn 1 appended after m-2.
    session.onParticipantTurn(elena, { id: "u1", role: "user", text: "Let us talk live.", done: true });
    await session.waitForCheckpoints();
    let chat = owui.chatsById.get("existing-42");
    assert.equal(chat.messages.length, 3);
    assert.equal(chat.messages[0].id, "m-1");
    assert.equal(chat.messages[1].id, "m-2");
    assert.equal(chat.messages[2].content, "Let us talk live.");
    assert.equal(chat.messages[2].parentId, "m-2");

    // Turn 2 updates the appended suffix in place without duplicating turn 1 or touching m-1/m-2.
    session.onParticipantTurn(elena, { id: "a1", role: "assistant", text: "Sounds great.", done: true });
    await session.waitForCheckpoints();
    chat = owui.chatsById.get("existing-42");
    assert.equal(chat.messages.length, 4);
    assert.equal(chat.messages[0].id, "m-1");
    assert.equal(chat.messages[1].id, "m-2");
    assert.equal(chat.messages[2].content, "Let us talk live.");
    assert.equal(chat.messages[3].content, "Elena: Sounds great.");

    // Back-to-back assistant turn merges cleanly into the same assistant message.
    session.onParticipantTurn(elena, { id: "a2", role: "assistant", text: "Where should we start?", done: true });
    await session.waitForCheckpoints();
    chat = owui.chatsById.get("existing-42");
    assert.equal(chat.messages.length, 4, "back-to-back assistant turns must stay merged");
    assert.equal(chat.messages[3].content, "Elena: Sounds great.\n\nElena: Where should we start?");

    await session.stop("client_stop");
    assert.equal(session.openWebUIChatId, "existing-42");
    assert.equal(owui.getChatSaveAttempts(), 0, "should never fork a new chat when existing chat succeeds");
  } finally {
    owui.server.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
