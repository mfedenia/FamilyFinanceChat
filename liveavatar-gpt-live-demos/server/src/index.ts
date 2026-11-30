/**
 * HTTP + WebSocket entrypoint.
 *
 *   POST /api/couple/start   → {family?, openwebui_token?}: start the couple meeting
 *   POST /api/session/start  → the original single-avatar tutor demo
 *   POST /api/session/stop   → tear one down
 *   GET  /healthz
 *   WS   /ws/:sessionId      → the browser leg: mic audio up; transcripts,
 *                              floor changes, and errors down
 *
 * In dev the web app runs on Vite (:5173) and proxies /api and /ws here, so
 * the browser sees one origin. In production this server also serves the built
 * frontend from web/dist (built for /practice/ in the container image).
 *
 * Two modes, chosen by environment (config.ts → deploy):
 *  - local (the default): no login, personas from local files or the
 *    COUPLE_OPENWEBUI_MODEL_* presets, upstream errors shown verbatim — the
 *    starter's behaviour, unchanged.
 *  - deployed (the compose service at https://<host>/practice/):
 *    AVATAR_AUTH=openwebui requires a signed-in Open WebUI student (auth.ts)
 *    and a websocket ticket (ticket.ts); AVATAR_PERSONA_SOURCE=openwebui
 *    reads the family's two spouse presets; plus the kill switch, the time
 *    limit, metrics on their own port, and plain-words errors.
 */

import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import { WebSocketServer } from "ws";
import type { ClientMessage, Speaker } from "../../shared/messages";
import { authenticate, type Student } from "./auth";
import { config, missingConfig } from "./config";
import { CoupleSession, PROFILES } from "./couple";
import { metrics, startMetricsServer, type StartFailureReason } from "./metrics";
import {
  canReadModel,
  loadPersonas,
  spousePresets,
  whoAmI,
  type OpenWebUIUser,
  type Personas,
} from "./openwebui";
import {
  LiveAvatarApiError,
  startSession as startUpstream,
  stopSession as stopUpstreamSession,
} from "./liveavatar";
import { addSession, getSession, liveCount, stopAll, stopSession, type LiveSession } from "./registry";
import { Session } from "./session";
import { redeemTicket, mintTicket } from "./ticket";

const WEB_DIST = fileURLToPath(new URL("../../web/dist", import.meta.url));
const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".css": "text/css",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".json": "application/json",
};

const AUTH_ON = config.deploy.auth === "openwebui";

// Deployed, students see plain words only; the real reason goes to the log
// (raw upstream errors can name providers, models and credit balances).
// Locally, the verbatim message is the right developer experience.
const PLAIN = {
  disabled: "Practice meetings are turned off right now.",
  unavailable: "The practice meeting is unavailable right now. Please try again later.",
  noFamily: 'Open this meeting from your family\'s chat in Open WebUI (the "Talk to the avatar" button).',
  forbidden: "That family is not available to your account.",
} as const;

/** Refuse a start: count it, log the real reason, answer the page. */
function refuse(
  res: ServerResponse,
  status: number,
  reason: StartFailureReason,
  message: string,
  detail = message,
): void {
  metrics.startFailed(reason);
  console.error(`[http] start refused (${reason}): ${detail}`);
  json(res, status, { error: message });
}

/** The plain message when deployed, the verbatim one locally. */
const say = (plain: string, verbatim: string): string => (AUTH_ON ? plain : verbatim);

const errorText = (err: unknown, fallback: string): string =>
  err instanceof LiveAvatarApiError ? err.message : err instanceof Error ? err.message : fallback;

/** `ws_path` for a new session; deployed, it carries the one-time ticket. */
function wsPath(session: LiveSession, student: Student | null): string {
  const path = `/ws/${session.sessionId}`;
  if (!AUTH_ON || !student) return path;
  session.ownerId = student.user.id;
  return `${path}?ticket=${encodeURIComponent(mintTicket(session.sessionId, student.user.id))}`;
}

/** Count the start, and arm the time limit when one is set (couple meetings). */
function launched(session: LiveSession): void {
  metrics.sessionStarted();
  if (session instanceof CoupleSession) {
    session.armTimeLimit(config.deploy.maxSessionMin * 60_000, () => {
      void stopSession(session.sessionId, "time_limit");
    });
  }
}

const server = createServer((req, res) => {
  void route(req, res).catch((err: unknown) => {
    console.error("[http] unhandled:", err);
    if (!res.headersSent) json(res, 500, { error: say(PLAIN.unavailable, "internal error") });
  });
});

async function route(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const path = new URL(req.url ?? "/", "http://localhost").pathname;

  if (path === "/healthz") {
    res.writeHead(200).end("ok");
    return;
  }
  if (req.method === "POST" && path === "/api/session/start") return handleStart(req, res);
  if (req.method === "POST" && path === "/api/couple/start") return handleCoupleStart(req, res);
  if (req.method === "POST" && path === "/api/session/stop") return handleStop(req, res);
  return serveStatic(res, path);
}

/**
 * The checks every start shares, before anything bills: kill switch, config,
 * and (deployed) the student's sign-in. Returns the student (null when auth is
 * off), or undefined after refusing.
 */
async function preflight(
  req: IncomingMessage,
  res: ServerResponse,
  bodyToken: unknown,
): Promise<Student | null | undefined> {
  if (!config.deploy.enabled) {
    refuse(res, 503, "disabled", PLAIN.disabled, "AVATAR_ENABLED=false");
    return undefined;
  }
  const missing = missingConfig();
  if (missing.length > 0) {
    const verbatim = `missing env vars: ${missing.join(", ")} — copy .env.example to .env`;
    refuse(res, AUTH_ON ? 503 : 500, "not_configured", say(PLAIN.unavailable, verbatim), verbatim);
    return undefined;
  }
  if (!AUTH_ON) return null;
  const auth = await authenticate(req, bodyToken);
  if (!auth.ok) {
    refuse(res, auth.status, auth.status === 401 ? "unauthenticated" : "not_configured", auth.message, auth.detail);
    return undefined;
  }
  return auth.student;
}

/** The original single-avatar tutor demo. Off in the deployed service (AVATAR_TUTOR_ENABLED=false). */
async function handleStart(req: IncomingMessage, res: ServerResponse): Promise<void> {
  if (!config.deploy.tutorEnabled) {
    json(res, 404, { error: "not found" });
    return;
  }
  const body = (await readJson(req)) as { openwebui_token?: unknown };
  const student = await preflight(req, res, body.openwebui_token);
  if (student === undefined) return;
  try {
    const upstream = await startUpstream();
    const session = new Session(upstream.sessionId, upstream.wsUrl, (id) => {
      void stopSession(id, "leg_died");
    });
    addSession(session);
    const path = wsPath(session, student);
    session.start();
    launched(session);
    console.log(`[http] session started: ${upstream.sessionId}`);
    json(res, 201, {
      session_id: upstream.sessionId,
      livekit_url: upstream.livekitUrl,
      livekit_client_token: upstream.livekitClientToken,
      // Relative on purpose: the browser dials the same origin it loaded from
      // (the Vite proxy in dev, this server in prod).
      ws_path: path,
    });
  } catch (err) {
    // Verbatim upstream errors are the right DX for a local starter: "out of
    // credits" or "invalid avatar_id" should reach the person who can fix it.
    // Deployed, the student gets plain words and the detail goes to the log.
    const message = errorText(err, "session start failed");
    refuse(res, 502, "upstream", say(PLAIN.unavailable, message), message);
  }
}

/**
 * Couple meeting: two LiveAvatar sessions (Tony, Antonella), started in
 * parallel. If either fails, the other is released before reporting — a
 * half-started meeting is a bill with one avatar.
 *
 * Order matters: every check that can fail without costing money (sign-in,
 * family access, personas) runs before either avatar starts billing.
 */
async function handleCoupleStart(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const body = (await readJson(req)) as { openwebui_token?: unknown; family?: unknown };
  const signedIn = await preflight(req, res, body.openwebui_token);
  if (signedIn === undefined) return;

  const familyId = typeof body.family === "string" && /^[a-z0-9_-]{1,64}$/i.test(body.family) ? body.family : "";
  const family = familyId ? `${config.deploy.familyPrefix}${familyId}` : config.openwebui.familyModel;

  // The signed-in student, so the meeting can be saved as THEIR chat. Deployed,
  // preflight has already checked it. Locally (as before) it is optional: the
  // token handed over by Open WebUI's "Talk to the avatar" button, or the
  // OPENWEBUI_STUDENT_TOKEN testing fallback. Kept in memory for this meeting only.
  let student: { token: string; user: OpenWebUIUser | null } | null = signedIn;
  if (!AUTH_ON) {
    const token =
      (typeof body.openwebui_token === "string" && body.openwebui_token.trim()) || config.openwebui.studentToken;
    if (token && config.openwebui.baseUrl) {
      try {
        student = { token, user: await whoAmI(token) };
      } catch (err) {
        const message = err instanceof Error ? err.message : "Open WebUI sign-in check failed";
        return refuse(res, 401, "unauthenticated", message);
      }
    }
  }

  // Deployed: the family the page was opened for decides the personas, and
  // the student must be allowed to read that family in Open WebUI.
  let presets: Record<Speaker, string> | undefined;
  if (config.deploy.personaSource === "openwebui") {
    if (!familyId) return refuse(res, 400, "bad_request", PLAIN.noFamily, "no family in the start request");
    if (signedIn) {
      try {
        if (!(await canReadModel(signedIn.token, family))) {
          return refuse(res, 403, "forbidden", PLAIN.forbidden, `${signedIn.user.email} cannot read ${family}`);
        }
      } catch (err) {
        return refuse(res, 503, "persona_unavailable", PLAIN.unavailable, errorText(err, "family check failed"));
      }
    }
    presets = spousePresets(family);
  }

  // Personas first (Open WebUI presets or local files): a wrong preset id or
  // key must fail before any avatar session starts billing.
  let personas: Personas;
  try {
    personas = await loadPersonas(presets);
  } catch (err) {
    const message = errorText(err, "could not load the personas");
    return refuse(res, 502, "persona_unavailable", say(PLAIN.unavailable, message), message);
  }
  const results = await Promise.allSettled([
    startUpstream(config.couple.tony.avatarId),
    startUpstream(config.couple.antonella.avatarId),
  ]);
  const [tony, antonella] = results;
  if (tony.status === "rejected" || antonella.status === "rejected") {
    for (const r of results) {
      if (r.status === "fulfilled") await stopUpstreamSession(r.value.sessionId).catch(() => {});
    }
    const err = (tony.status === "rejected" ? tony.reason : (antonella as PromiseRejectedResult).reason) as unknown;
    const message = errorText(err, "meeting start failed");
    return refuse(res, 502, "upstream", say(PLAIN.unavailable, message), message);
  }
  const meeting = new CoupleSession(
    tony.value,
    antonella.value,
    personas,
    (id) => {
      void stopSession(id, "leg_died");
    },
    student,
    family,
  );
  addSession(meeting);
  const path = wsPath(meeting, signedIn);
  meeting.start();
  launched(meeting);
  console.log(
    `[http] couple meeting started: ${meeting.sessionId}` +
      ` (personas: ${personas.source};` +
      ` knowledge: tony ${describeKnowledge(personas, "tony")}, antonella ${describeKnowledge(personas, "antonella")};` +
      ` save to Open WebUI: ${student ? (student.user?.email ?? "yes") : "no"})`,
  );
  json(res, 201, {
    session_id: meeting.sessionId,
    ws_path: path,
    avatars: Object.fromEntries(
      (["tony", "antonella"] as const).map((who) => {
        const up = who === "tony" ? tony.value : antonella.value;
        return [
          who,
          {
            name: PROFILES[who].name,
            livekit_url: up.livekitUrl,
            livekit_client_token: up.livekitClientToken,
          },
        ];
      }),
    ),
  });
}

function describeKnowledge(p: Personas, who: "tony" | "antonella"): string {
  const k = p.knowledge[who];
  if (!k.collections.length) return "none";
  return `${k.files.length} files${k.truncated ? " (cut to fit; rest by retrieval)" : ""}, ${k.collections.length} collections`;
}

async function handleStop(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const body = (await readJson(req)) as { session_id?: string; openwebui_token?: unknown };
  if (typeof body.session_id !== "string") {
    res.writeHead(204).end();
    return;
  }
  const session = getSession(body.session_id);
  // Deployed: only the student who started a meeting may stop it.
  if (AUTH_ON && session?.ownerId) {
    const auth = await authenticate(req, body.openwebui_token);
    if (!auth.ok || auth.student.user.id !== session.ownerId) {
      console.warn(`[http] stop refused for ${body.session_id.slice(0, 8)}: ${auth.ok ? "not the owner" : auth.detail}`);
      json(res, 403, { error: "not your meeting" });
      return;
    }
  }
  await stopSession(body.session_id, "client_stop");
  // Already-gone is success: the caller wanted it gone and it is gone. A
  // couple meeting reports whether it reached Open WebUI (saved at stop).
  json(res, 200, {
    openwebui_chat_id: session instanceof CoupleSession ? session.openWebUIChatId : null,
  });
}

async function serveStatic(res: ServerResponse, pathname: string): Promise<void> {
  let rel = decodeURIComponent(pathname);
  if (rel === "/" || rel === "") rel = "/index.html";
  const filePath = normalize(join(WEB_DIST, rel));
  if (!filePath.startsWith(normalize(WEB_DIST))) {
    res.writeHead(403).end();
    return;
  }
  try {
    if ((await stat(filePath)).isDirectory()) throw new Error("dir");
    res.writeHead(200, { "Content-Type": MIME[extname(filePath)] ?? "application/octet-stream" });
    res.end(await readFile(filePath));
  } catch {
    // Overlay compositions must 404 rather than fall through to the app shell:
    // the hyperframes player would load index.html with a 200, find no
    // timeline, and report a generic timeout that looks like a broken
    // composition instead of a missing file.
    if (rel.startsWith("/overlays/")) {
      res.writeHead(404).end("composition not found");
      return;
    }
    try {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(await readFile(join(WEB_DIST, "index.html")));
    } catch {
      res.writeHead(404).end("not found — in dev, use the Vite server (pnpm dev)");
    }
  }
}

// ── browser websocket ─────────────────────────────────────────────────────────

const wss = new WebSocketServer({ noServer: true });

server.on("upgrade", (req, socket, head) => {
  const url = new URL(req.url ?? "", "http://x");
  const match = /^\/ws\/([A-Za-z0-9_-]+)$/.exec(url.pathname);
  const session = match?.[1] ? getSession(match[1]) : undefined;
  if (!session) {
    socket.write("HTTP/1.1 404 Not Found\r\n\r\n");
    socket.destroy();
    return;
  }
  // Deployed: the one-time ticket from the start response, for this session
  // and the student who started it. Nothing else opens the meeting.
  if (AUTH_ON) {
    const check = redeemTicket(url.searchParams.get("ticket"), session.sessionId);
    if (!check.ok || check.ownerId !== session.ownerId) {
      console.warn(`[ws] refused for ${session.sessionId.slice(0, 8)}: ${check.ok ? "ticket owner mismatch" : check.reason}`);
      socket.write("HTTP/1.1 401 Unauthorized\r\n\r\n");
      socket.destroy();
      return;
    }
  }
  wss.handleUpgrade(req, socket, head, (ws) => {
    // One browser per session. The loser of a race (second tab, double click)
    // closes without entering the teardown below, so it cannot stop the
    // winner's session.
    if (!session.tryAttachFrontend(ws)) {
      ws.close(1008, "already connected");
      return;
    }
    console.log(`[ws] browser attached: ${session.sessionId}`);

    ws.on("message", (raw) => {
      let msg: ClientMessage;
      try {
        msg = JSON.parse(raw.toString()) as ClientMessage;
      } catch {
        return;
      }
      if (msg.type === "mic_audio" && typeof msg.audio === "string" && msg.audio) {
        session.sendMicAudio(msg.audio);
      } else if (msg.type === "stop") {
        ws.close(1000);
      }
    });

    ws.on("close", () => {
      session.detachFrontend(ws);
      // The browser leaving ends the session — there is no reconnect path, and
      // a session nobody is watching should not keep billing.
      void stopSession(session.sessionId, "frontend_disconnect");
    });
  });
});

// ── boot ──────────────────────────────────────────────────────────────────────

server.listen(config.port, () => {
  console.log(`[server] listening on http://localhost:${config.port}`);
  const d = config.deploy;
  if (AUTH_ON || d.personaSource === "openwebui" || !d.enabled || d.maxSessionMin > 0 || !d.tutorEnabled) {
    console.log(
      `[server] deployed mode: sign-in ${d.auth}, personas ${d.personaSource === "openwebui" ? "from the family's Open WebUI presets" : "as configured locally"}, ` +
        `meetings ${d.enabled ? "enabled" : "DISABLED (AVATAR_ENABLED=false)"}, ` +
        `limit ${d.maxSessionMin > 0 ? `${d.maxSessionMin} min` : "none"}, tutor ${d.tutorEnabled ? "on" : "off"}`,
    );
  }
  if (!AUTH_ON) console.log("[server] no sign-in required (AVATAR_AUTH=none) — local use only");
  const missing = missingConfig();
  if (missing.length > 0) {
    console.warn(`[server] ⚠ missing env vars: ${missing.join(", ")} — sessions will not start`);
    console.warn("[server]   copy .env.example to .env at the repo root and fill it in");
  }
});

startMetricsServer(config.deploy.metricsPort, liveCount);

// Sessions live in this process; a shutdown is the end of them. Stop them
// upstream on the way out rather than leaving them to the billing clock.
for (const signal of ["SIGINT", "SIGTERM"] as const) {
  process.on(signal, () => {
    void stopAll().finally(() => process.exit(0));
  });
}

function json(res: ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

function readJson(req: IncomingMessage): Promise<unknown> {
  return new Promise((resolve) => {
    let data = "";
    req.on("data", (chunk: Buffer) => (data += chunk.toString()));
    req.on("end", () => {
      try {
        resolve(data ? JSON.parse(data) : {});
      } catch {
        resolve({});
      }
    });
    req.on("error", () => resolve({}));
  });
}
