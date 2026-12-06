/**
 * HTTP + WebSocket entrypoint for the FamilyFinanceChat Avatar service.
 *
 *   POST /api/couple/start   (alias: /api/meeting/start)
 *     → authenticates student, checks Open WebUI model access, resolves the
 *       scenario (1..N characters), mints LiveAvatar LITE sessions, returns
 *       LiveKit credentials + a single-use WebSocket ticket + stop_token.
 *   POST /api/session/stop   → verifies stop_token, tears down session, returns
 *                              saved openwebui_chat_id.
 *   GET  /healthz            → liveness probe + live session count.
 *   WS   /ws/:sessionId?ticket=...
 *     → single-use ticket-authenticated browser leg: mic audio up; transcripts,
 *       floor events, warnings, and errors down.
 *
 * In dev Vite (:5173) proxies /api and /ws here. In production this server
 * serves web/dist itself behind Caddy at /avatar/.
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { WebSocketServer } from "ws";
import type { ClientMessage } from "../../shared/messages";
import { config, missingConfig } from "./config";
import { CoupleSession } from "./couple";
import {
  LiveAvatarApiError,
  startSession as startUpstream,
  stopSession as stopUpstreamSession,
  type StartedSession,
} from "./liveavatar";
import {
  fetchChatHistory,
  syncAvatarSuggestionPrompts,
  userCanAccessModel,
  whoAmI,
  type OpenWebUIUser,
} from "./openwebui";
import {
  activeSessionCount,
  addSession,
  consumeWsTicket,
  getSession,
  mintWsTicket,
  stopAll,
  stopSession,
  stopUserSessions,
  verifyStopToken,
} from "./registry";
import { loadScenario, type ScenarioPlan } from "./scenario";

const WEB_DIST = fileURLToPath(new URL("../../web/dist", import.meta.url));
const MAX_BODY_BYTES = 64 * 1024;
const MODEL_ID_RE = /^[a-zA-Z0-9._:@/-]{1,128}$/;
const CHAT_ID_RE = /^[a-zA-Z0-9_-]{1,128}$/;

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".json": "application/json",
};

export interface StartDeps {
  startUpstream?: (avatarId?: string) => Promise<StartedSession>;
  stopUpstream?: (sessionId: string) => Promise<void>;
}

/** Resolve requested model ID from `{ model, family }` body fields. */
export function resolveRequestedModelId(body: { model?: unknown; family?: unknown }): string {
  if (typeof body.model === "string" && MODEL_ID_RE.test(body.model.trim())) {
    return body.model.trim();
  }
  if (typeof body.family === "string" && body.family.trim()) {
    const raw = body.family.trim();
    if (MODEL_ID_RE.test(raw)) {
      return raw.startsWith("family-") ? raw : `family-${raw}`;
    }
  }
  return config.openwebui.familyModel;
}

export function createAppServer(deps: StartDeps = {}): Server {
  const startAvatar = deps.startUpstream ?? startUpstream;
  const stopAvatar = deps.stopUpstream ?? stopUpstreamSession;

  const server = createServer((req, res) => {
    void route(req, res).catch((err: unknown) => {
      console.error("[http] unhandled:", err);
      if (!res.headersSent) json(res, 500, { error: "internal error" });
    });
  });

  async function route(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const path = new URL(req.url ?? "/", "http://localhost").pathname;

    if (path === "/healthz") {
      json(res, 200, {
        ok: true,
        live_sessions: activeSessionCount(),
        max_sessions: config.security.maxConcurrentSessions,
      });
      return;
    }
    if (req.method === "POST" && (path === "/api/couple/start" || path === "/api/meeting/start")) {
      return handleMeetingStart(req, res);
    }
    if (req.method === "POST" && path === "/api/session/stop") {
      return handleStop(req, res);
    }
    return serveStatic(res, path);
  }

  async function handleMeetingStart(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const missing = missingConfig();
    if (missing.length > 0) {
      json(res, 500, { error: `missing env vars: ${missing.join(", ")} — configure .env` });
      return;
    }

    let body: { openwebui_token?: unknown; model?: unknown; family?: unknown; chat_id?: unknown };
    try {
      body = (await readJson(req)) as typeof body;
    } catch (err) {
      json(res, 413, { error: err instanceof Error ? err.message : "request body too large" });
      return;
    }

    const modelId = resolveRequestedModelId(body);
    const targetChatId =
      typeof body.chat_id === "string" && CHAT_ID_RE.test(body.chat_id.trim()) ? body.chat_id.trim() : null;

    // 1. Authenticate student against Open WebUI.
    let student: { token: string; user: OpenWebUIUser | null } | null = null;
    const { requireAuth, enforceModelAccess } = config.security;
    const submittedToken = typeof body.openwebui_token === "string" ? body.openwebui_token.trim() : "";
    const token = requireAuth ? submittedToken : submittedToken || config.openwebui.studentToken;

    if (requireAuth && !config.openwebui.baseUrl) {
      json(res, 500, { error: "Open WebUI is required for student authentication." });
      return;
    }
    if (requireAuth && !token) {
      json(res, 401, {
        error: "Sign-in required — please launch the avatar meeting from inside Open WebUI.",
      });
      return;
    }

    if (token && config.openwebui.baseUrl) {
      try {
        student = { token, user: await whoAmI(token) };
      } catch (err) {
        const message = err instanceof Error ? err.message : "Open WebUI sign-in check failed";
        console.error(`[http] meeting start auth failed: ${message}`);
        json(res, 401, { error: message });
        return;
      }

      // 2. Verify the student is permitted to access this model in Open WebUI
      // (prevents bypassing exam visibility/group restrictions via ?model=...).
      if (requireAuth && !student.user?.id) {
        json(res, 401, { error: "Sign-in required — please launch the avatar meeting from inside Open WebUI." });
        return;
      }
      if (enforceModelAccess) {
        try {
          const allowed = await userCanAccessModel(token, modelId);
          if (!allowed) {
            console.warn(
              `[http] access denied: ${student.user?.email ?? "api-key"} requested inaccessible model "${modelId}"`,
            );
            json(res, 403, { error: `You do not have access to scenario "${modelId}" in Open WebUI.` });
            return;
          }
        } catch (err) {
          const message = err instanceof Error ? err.message : "could not verify model access";
          console.error(`[http] model access check error: ${message}`);
          json(res, 502, { error: message });
          return;
        }
      }
    }

    // 3. Per-student session cleanup & global capacity check.
    if (student?.user?.id) {
      const replaced = await stopUserSessions(student.user.id);
      if (replaced > 0) {
        console.log(`[http] replaced ${replaced} prior session(s) for ${student.user.email}`);
      }
    }
    if (activeSessionCount() >= config.security.maxConcurrentSessions) {
      json(res, 503, {
        error: "All avatar meeting slots are currently busy — please wait a moment and try again.",
      });
      return;
    }

    // 4. Resolve scenario (cast, personas, knowledge) + prior chat history.
    let scenario: ScenarioPlan;
    try {
      scenario = await loadScenario(modelId);
    } catch (err) {
      const message = err instanceof Error ? err.message : "could not load scenario";
      console.error(`[http] scenario load failed for "${modelId}": ${message}`);
      json(res, 502, { error: message });
      return;
    }

    const priorHistory =
      student && targetChatId
        ? await fetchChatHistory(
            student.token,
            targetChatId,
            scenario.characters.map((c) => c.name),
          )
        : [];

    // 5. Start 1..N LiveAvatar sessions in parallel; release any succeeded ones on partial failure.
    const results = await Promise.allSettled(
      scenario.characters.map((c) => startAvatar(c.avatarId)),
    );
    const failed = results.find((r): r is PromiseRejectedResult => r.status === "rejected");
    if (failed) {
      for (const r of results) {
        if (r.status === "fulfilled") await stopAvatar(r.value.sessionId).catch(() => {});
      }
      const err = failed.reason as unknown;
      const message =
        err instanceof LiveAvatarApiError
          ? err.message
          : err instanceof Error
            ? err.message
            : "meeting start failed";
      console.error(`[http] LiveAvatar start failed: ${message}`);
      json(res, 502, { error: message });
      return;
    }

    const upstreams: Record<string, StartedSession> = {};
    scenario.characters.forEach((c, idx) => {
      upstreams[c.id] = (results[idx] as PromiseFulfilledResult<StartedSession>).value;
    });

    const meeting = new CoupleSession(
      scenario,
      upstreams,
      (id, reason) => {
        void stopSession(id, reason ?? "leg_died");
      },
      student,
      targetChatId,
      priorHistory,
    );
    addSession(meeting);
    const wsTicket = mintWsTicket(meeting.sessionId);
    meeting.start();

    const knowledgeSummary = scenario.characters
      .map((c) => {
        const k = c.knowledge;
        return `${c.id}: ${k.collections.length ? `${k.files.length} files/${k.collections.length} cols` : "none"}`;
      })
      .join(", ");
    console.log(
      `[http] meeting started: ${meeting.sessionId} model=${modelId} cast=[${scenario.characters.map((c) => c.name).join(", ")}]` +
        ` (${knowledgeSummary}; prior=${priorHistory.length} turns; save=${student ? `${student.user?.email ?? "yes"}${targetChatId ? ` → chat ${targetChatId}` : " (new chat)"}` : "no"})`,
    );

    const avatarList = scenario.characters.map((c) => ({
      id: c.id,
      name: c.name,
      full_name: c.fullName,
      role: c.role,
      color: c.color,
      livekit_url: upstreams[c.id]!.livekitUrl,
      livekit_client_token: upstreams[c.id]!.livekitClientToken,
    }));

    json(res, 201, {
      session_id: meeting.sessionId,
      stop_token: meeting.stopToken,
      ws_path: `/ws/${meeting.sessionId}?ticket=${encodeURIComponent(wsTicket)}`,
      model_id: scenario.modelId,
      scenario_title: scenario.title,
      characters: avatarList,
      // Backward-compatible map form for callers expecting `avatars[speaker]`.
      avatars: Object.fromEntries(avatarList.map((a) => [a.id, a])),
    });
  }

  async function handleStop(req: IncomingMessage, res: ServerResponse): Promise<void> {
    let body: { session_id?: unknown; stop_token?: unknown };
    try {
      body = (await readJson(req)) as typeof body;
    } catch {
      res.writeHead(400).end();
      return;
    }
    if (typeof body.session_id !== "string" || !body.session_id) {
      res.writeHead(204).end();
      return;
    }
    const session = getSession(body.session_id);
    if (!session) {
      // Already-gone is idempotent success.
      json(res, 200, { openwebui_chat_id: null });
      return;
    }
    if (!verifyStopToken(session, body.stop_token)) {
      json(res, 403, { error: "invalid stop_token" });
      return;
    }
    await stopSession(body.session_id, "client_stop");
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
      try {
        res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
        res.end(await readFile(join(WEB_DIST, "index.html")));
      } catch {
        res.writeHead(404).end("not found — in dev, use the Vite server (pnpm dev)");
      }
    }
  }

  // ── browser websocket ───────────────────────────────────────────────────────

  const wss = new WebSocketServer({ noServer: true });

  server.on("upgrade", (req, socket, head) => {
    const parsedUrl = new URL(req.url ?? "", "http://localhost");
    const match = /^\/ws\/([A-Za-z0-9_-]+)$/.exec(parsedUrl.pathname);
    const sessionId = match?.[1];
    const session = sessionId ? getSession(sessionId) : undefined;
    if (!session || !sessionId) {
      socket.write("HTTP/1.1 404 Not Found\r\n\r\n");
      socket.destroy();
      return;
    }
    const ticket = parsedUrl.searchParams.get("ticket");
    if (!consumeWsTicket(sessionId, ticket)) {
      socket.write("HTTP/1.1 401 Unauthorized\r\n\r\n");
      socket.destroy();
      return;
    }
    wss.handleUpgrade(req, socket, head, (ws) => {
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
        void stopSession(session.sessionId, "frontend_disconnect");
      });
    });
  });

  return server;
}

function json(res: ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

function readJson(req: IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    let data = "";
    let bytes = 0;
    req.on("data", (chunk: Buffer) => {
      bytes += chunk.length;
      if (bytes > MAX_BODY_BYTES) {
        req.destroy();
        reject(new Error("request body too large"));
        return;
      }
      data += chunk.toString();
    });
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

// ── boot (only when run directly, not when imported by tests) ───────────────

const isMain = process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1]);
if (isMain) {
  const server = createAppServer();
  server.listen(config.port, () => {
    console.log(`[server] listening on http://localhost:${config.port}`);
    console.log(
      `[server] security: requireAuth=${config.security.requireAuth}, enforceModelAccess=${config.security.enforceModelAccess}, maxSessions=${config.security.maxConcurrentSessions}, maxDuration=${Math.round(config.security.maxSessionDurationMs / 60_000)}m`,
    );
    const missing = missingConfig();
    if (missing.length > 0) {
      console.warn(`[server] ⚠ missing env vars: ${missing.join(", ")} — sessions will not start`);
    }
    if (config.security.syncSuggestionPromptsMs > 0 && config.openwebui.baseUrl && config.openwebui.apiKey) {
      const runSync = () => {
        void syncAvatarSuggestionPrompts().catch((err: unknown) => {
          console.warn(`[openwebui] suggestion-prompt sync failed: ${err instanceof Error ? err.message : err}`);
        });
      };
      runSync();
      setInterval(runSync, config.security.syncSuggestionPromptsMs).unref();
    }
  });

  for (const signal of ["SIGINT", "SIGTERM"] as const) {
    process.on(signal, () => {
      void stopAll().finally(() => process.exit(0));
    });
  }
}
