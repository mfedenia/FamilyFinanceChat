/**
 * Deployed mode: the Open WebUI sign-in guard, family access, spouse presets
 * from Open WebUI, the kill switch, the tutor switch, websocket tickets — and
 * that local mode (no deploy variables) still behaves as before.
 *
 * The real server runs as a child process against two local stand-ins: an
 * Open WebUI shaped after v0.13.4's routers, and a LiveAvatar that records
 * every call and fails it. "No LiveAvatar call" is how a test proves a
 * refusal happened before anything could bill. No network, no real keys.
 *
 *   cd server && npx tsx --test test/deploy-mode.test.ts
 */
import { test, after } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import { once } from "node:events";
import { spawn, type ChildProcess } from "node:child_process";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";

const SERVER_DIR = fileURLToPath(new URL("..", import.meta.url));

// ── ticket unit tests (no server needed) ─────────────────────────────────────

const { mintTicket, redeemTicket, TICKET_TTL_MS } = await import("../src/ticket");

test("ticket: valid once, for its own session and owner", () => {
  const t = mintTicket("sess-1", "user-1");
  assert.deepEqual(redeemTicket(t, "sess-1"), { ok: true, ownerId: "user-1" });
  assert.deepEqual(redeemTicket(t, "sess-1"), { ok: false, reason: "reused" });
});

test("ticket: missing, forged, wrong session and expired are refused", () => {
  assert.equal(redeemTicket(null, "s").ok, false);
  assert.deepEqual(redeemTicket("a.b.c", "s"), { ok: false, reason: "malformed" });

  const t = mintTicket("sess-2", "user-2");
  const [sid, , exp, mac] = t.split(".");
  const forged = `${sid}.${Buffer.from("someone-else").toString("base64url")}.${exp}.${mac}`;
  assert.deepEqual(redeemTicket(forged, "sess-2"), { ok: false, reason: "bad_signature" });

  assert.deepEqual(redeemTicket(mintTicket("sess-3", "u"), "sess-other"), { ok: false, reason: "wrong_session" });

  const old = mintTicket("sess-4", "u", Date.now() - TICKET_TTL_MS - 1);
  assert.deepEqual(redeemTicket(old, "sess-4"), { ok: false, reason: "expired" });
});

// ── stand-ins ───────────────────────────────────────────────────────────────

interface Seen {
  auth: string;
  path: string;
}

async function listen(server: Server): Promise<string> {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
}

/** Open WebUI: auths/ and models/model, with v0.13's answers. */
const owuiSeen: Seen[] = [];
const owui = createServer((req, res) => {
  const url = new URL(req.url!, "http://x");
  const auth = String(req.headers.authorization ?? "");
  owuiSeen.push({ auth, path: url.pathname + url.search });
  const send = (status: number, data: unknown) => {
    res.writeHead(status, { "content-type": "application/json" });
    res.end(JSON.stringify(data));
  };
  if (url.pathname === "/api/v1/auths/") {
    if (auth === "Bearer student-jwt") return send(200, { id: "u-1", name: "Sam Student", email: "sam@example.edu", role: "user" });
    if (auth === "Bearer pending-jwt") return send(200, { id: "u-2", name: "New", email: "new@example.edu", role: "pending" });
    if (auth === "Bearer an-api-key") return send(403, { detail: "A human session is required." });
    return send(401, { detail: "Not authenticated" });
  }
  if (url.pathname === "/api/v1/models/model") {
    const id = url.searchParams.get("id") ?? "";
    if (auth === "Bearer student-jwt") {
      // The student may read the family's text model; params are stripped for read-only users.
      return id === "family-beckham" ? send(200, { id, params: {}, meta: {} }) : send(403, { detail: "Access prohibited" });
    }
    if (auth === "Bearer admin-key") {
      if (id === "family-beckham-tony") return send(200, { id, params: { system: "You are Tony (from Open WebUI)." }, meta: {} });
      if (id === "family-beckham-antonella")
        return send(200, { id, params: { system: "You are Antonella (from Open WebUI)." }, meta: {} });
      return send(404, { detail: "not found" });
    }
    return send(401, { detail: "Not authenticated" });
  }
  send(404, { detail: "not found" });
});

/** LiveAvatar: records every call and fails it, so nothing can start. */
const liveAvatarSeen: string[] = [];
const liveAvatar = createServer((req, res) => {
  liveAvatarSeen.push(req.url!);
  res.writeHead(500, { "content-type": "application/json" });
  res.end(JSON.stringify({ message: "stand-in LiveAvatar: out of credits" }));
});

const OWUI = await listen(owui);
const LIVEAVATAR = await listen(liveAvatar);

// ── the real server, as a child process ─────────────────────────────────────

const children: ChildProcess[] = [];
after(() => {
  for (const c of children) c.kill();
  owui.close();
  liveAvatar.close();
});

async function freePort(): Promise<number> {
  const s = createServer();
  s.listen(0, "127.0.0.1");
  await once(s, "listening");
  const { port } = s.address() as AddressInfo;
  s.close();
  return port;
}

/** Start the app with exactly these settings (nothing inherited from a developer's shell). */
async function startApp(settings: Record<string, string>): Promise<string> {
  const env: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v === undefined || /^(AVATAR_|OPENWEBUI_|COUPLE_|LIVEAVATAR_|OPENAI_|STUDENT_|TRANSCRIPTS_)/.test(k)) continue;
    env[k] = v;
  }
  const port = await freePort();
  Object.assign(env, { PORT: String(port), LIVEAVATAR_API_URL: LIVEAVATAR, ...settings });
  const child = spawn(process.execPath, ["--import", "tsx", "src/index.ts"], { cwd: SERVER_DIR, env, stdio: ["ignore", "pipe", "pipe"] });
  children.push(child);
  let log = "";
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`app did not start:\n${log}`)), 20_000);
    const onData = (chunk: Buffer) => {
      log += chunk.toString();
      if (log.includes("[server] listening")) {
        clearTimeout(timer);
        resolve();
      }
    };
    child.stdout!.on("data", onData);
    child.stderr!.on("data", onData);
    child.on("exit", (code) => reject(new Error(`app exited (${code}):\n${log}`)));
  });
  return `http://127.0.0.1:${port}`;
}

const DEPLOYED = {
  LIVEAVATAR_API_KEY: "test-only",
  OPENAI_API_KEY: "test-only",
  AVATAR_AUTH: "openwebui",
  AVATAR_PERSONA_SOURCE: "openwebui",
  AVATAR_TUTOR_ENABLED: "false",
  AVATAR_MAX_SESSION_MIN: "15",
  OPENWEBUI_BASE_URL: OWUI,
  OPENWEBUI_API_KEY: "admin-key",
  // Must be ignored when deployed: it would let anyone start meetings as this student.
  OPENWEBUI_STUDENT_TOKEN: "student-jwt",
};

async function post(base: string, path: string, body: unknown, headers: Record<string, string> = {}) {
  const r = await fetch(`${base}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json", ...headers },
    body: JSON.stringify(body),
  });
  const text = await r.text();
  return { status: r.status, body: text ? JSON.parse(text) : null };
}

const deployed = await startApp(DEPLOYED);

test("deployed: no sign-in → 401, nothing billed (the server-side test token is ignored)", async () => {
  liveAvatarSeen.length = 0;
  const r = await post(deployed, "/api/couple/start", { family: "beckham" });
  assert.equal(r.status, 401);
  assert.match(r.body.error, /sign in to Open WebUI/);
  assert.equal(liveAvatarSeen.length, 0);
});

test("deployed: an API key or a pending account is not a signed-in student", async () => {
  liveAvatarSeen.length = 0;
  const key = await post(deployed, "/api/couple/start", { family: "beckham", openwebui_token: "an-api-key" });
  assert.equal(key.status, 401);
  const pending = await post(deployed, "/api/couple/start", { family: "beckham", openwebui_token: "pending-jwt" });
  assert.equal(pending.status, 401);
  assert.match(pending.body.error, /waiting for approval/);
  assert.equal(liveAvatarSeen.length, 0);
});

test("deployed: the token is accepted from the body, a Bearer header or Open WebUI's cookie", async () => {
  // All three pass sign-in and stop at the next check (no family given).
  for (const [body, headers] of [
    [{ openwebui_token: "student-jwt" }, {}],
    [{}, { authorization: "Bearer student-jwt" }],
    [{}, { cookie: "theme=dark; token=student-jwt" }],
  ] as const) {
    const r = await post(deployed, "/api/couple/start", body, headers);
    assert.equal(r.status, 400, JSON.stringify(r.body));
    assert.match(r.body.error, /Talk to the avatar/);
  }
  assert.equal(liveAvatarSeen.length, 0);
});

test("deployed: a family the student cannot read → 403, nothing billed", async () => {
  liveAvatarSeen.length = 0;
  const r = await post(deployed, "/api/couple/start", { family: "secret", openwebui_token: "student-jwt" });
  assert.equal(r.status, 403);
  assert.equal(liveAvatarSeen.length, 0);
});

test("deployed: personas come from the family's two spouse presets, read with the admin key, before any avatar starts", async () => {
  owuiSeen.length = 0;
  liveAvatarSeen.length = 0;
  const r = await post(deployed, "/api/couple/start", { family: "beckham", openwebui_token: "student-jwt" });
  // The stand-in LiveAvatar fails every call: the student sees plain words, not its message.
  assert.equal(r.status, 502);
  assert.doesNotMatch(r.body.error, /out of credits/);
  const presetReads = owuiSeen.filter((s) => s.path.startsWith("/api/v1/models/model?id=family-beckham-"));
  assert.deepEqual(
    presetReads.map((s) => [s.auth, s.path]).sort(),
    [
      ["Bearer admin-key", "/api/v1/models/model?id=family-beckham-antonella"],
      ["Bearer admin-key", "/api/v1/models/model?id=family-beckham-tony"],
    ],
  );
  // The access check used the student's own token, on the family's text model.
  assert.ok(owuiSeen.some((s) => s.auth === "Bearer student-jwt" && s.path === "/api/v1/models/model?id=family-beckham"));
  // Only after all that did it try to start the avatars.
  assert.ok(liveAvatarSeen.length > 0);
});

test("deployed: the tutor demo is off; stopping an unknown session is still a no-op", async () => {
  const tutor = await post(deployed, "/api/session/start", { openwebui_token: "student-jwt" });
  assert.equal(tutor.status, 404);
  const stop = await post(deployed, "/api/session/stop", { session_id: "no-such-session" });
  assert.equal(stop.status, 200);
});

test("deployed: the kill switch refuses before anything else", async () => {
  const off = await startApp({ ...DEPLOYED, AVATAR_ENABLED: "false" });
  liveAvatarSeen.length = 0;
  owuiSeen.length = 0;
  const r = await post(off, "/api/couple/start", { family: "beckham", openwebui_token: "student-jwt" });
  assert.equal(r.status, 503);
  assert.match(r.body.error, /turned off/);
  assert.equal(owuiSeen.length, 0);
  assert.equal(liveAvatarSeen.length, 0);
});

test("local mode is unchanged: no sign-in, verbatim errors, tutor on", async () => {
  const local = await startApp({});
  // No keys: the same 500 and message as before this change.
  const couple = await post(local, "/api/couple/start", {});
  assert.equal(couple.status, 500);
  assert.equal(couple.body.error, "missing env vars: LIVEAVATAR_API_KEY, OPENAI_API_KEY — copy .env.example to .env");
  const tutor = await post(local, "/api/session/start", {});
  assert.equal(tutor.status, 500);

  // With keys but no login: it goes straight to LiveAvatar, whose error is shown verbatim.
  const keyed = await startApp({ LIVEAVATAR_API_KEY: "test-only", OPENAI_API_KEY: "test-only" });
  liveAvatarSeen.length = 0;
  const r = await post(keyed, "/api/couple/start", { family: "beckham" });
  assert.equal(r.status, 502);
  assert.match(r.body.error, /out of credits/);
  assert.ok(liveAvatarSeen.length > 0);
});
