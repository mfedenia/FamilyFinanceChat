/**
 * Every call this bridge makes to Open WebUI, in one module.
 *
 * Compatibility policy: Open WebUI is reached ONLY through its public REST API
 * (surface A7), and only from this file, so an upstream change breaks in one
 * place and AV7's contract test covers all of it. Never read Open WebUI's
 * database or call undocumented internals from anywhere else.
 *
 * Endpoints used, checked against Open WebUI v0.11.4 (2026-11-22):
 *
 *   GET /api/v1/models/all   admin only. Every workspace model record with
 *                            `params` (incl. `params.system`, the system
 *                            prompt) and `meta` (incl. `meta.tags`,
 *                            `meta.knowledge`). Non-admin endpoints strip
 *                            `params` from read-only callers by design.
 *
 * AV3 (login check) and AV4 (transcript write-back) add their calls here.
 */

import { config } from "./config";

const REQUEST_TIMEOUT_MS = 10_000;

export class OpenWebUIError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

/** The subset of Open WebUI's ModelModel this bridge reads. */
export interface OpenWebUIModel {
  id: string;
  name: string;
  is_active?: boolean;
  params?: { system?: unknown; [key: string]: unknown };
  meta?: {
    description?: unknown;
    tags?: unknown;
    knowledge?: unknown;
    [key: string]: unknown;
  };
}

async function get(path: string, bearer: string): Promise<unknown> {
  if (!config.openwebui.baseUrl) {
    throw new OpenWebUIError(0, "OPENWEBUI_BASE_URL is not set");
  }
  const response = await fetch(`${config.openwebui.baseUrl}${path}`, {
    headers: { Authorization: `Bearer ${bearer}`, Accept: "application/json" },
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    const body = (await response.text().catch(() => "")).slice(0, 300);
    throw new OpenWebUIError(
      response.status,
      `Open WebUI GET ${path} returned ${response.status}: ${body}`,
    );
  }
  return response.json();
}

/** All workspace models, system prompts included. Requires an admin key. */
export async function listAllModels(): Promise<OpenWebUIModel[]> {
  const body = await get("/api/v1/models/all", config.openwebui.apiKey);
  if (!Array.isArray(body)) {
    throw new OpenWebUIError(0, "Open WebUI /api/v1/models/all did not return a list");
  }
  return body.filter(
    (m): m is OpenWebUIModel =>
      !!m && typeof m === "object" && typeof (m as OpenWebUIModel).id === "string",
  );
}

/** Tag names on a model, as Open WebUI normalises them: [{name}] → ["name"]. */
export function modelTags(model: OpenWebUIModel): string[] {
  const tags = model.meta?.tags;
  if (!Array.isArray(tags)) return [];
  return tags
    .map((t) => (t && typeof t === "object" ? (t as { name?: unknown }).name : t))
    .filter((n): n is string => typeof n === "string" && n.trim() !== "")
    .map((n) => n.trim());
}


/**
 * AV4 / B13 — Save finalized avatar transcript turns to Open WebUI.
 * The authenticated student information will be supplied by AV3.
 */

export interface AvatarStudentAuth {
  userId: string;
  token: string;
}

export interface AvatarTranscriptTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  done: boolean;
}

interface AvatarChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  parentId: string | null;
  childrenIds: string[];
  timestamp: number;
  metadata?: { avatarTurnId?: string };
  model?: string;
  done?: boolean;
}

interface AvatarChatPayload {
  title?: string;
  models?: string[];
  messages?: AvatarChatMessage[];
  history?: {
    currentId?: string | null;
    messages?: Record<string, AvatarChatMessage>;
  };
  [key: string]: unknown;
}

interface AvatarChatResponse {
  id: string;
  user_id?: string;
  chat: AvatarChatPayload;
}

function checkAvatarChatOwner(
  record: AvatarChatResponse,
  auth: AvatarStudentAuth,
): void {
  if (!auth.userId || !auth.token) {
    throw new OpenWebUIError(0, "Verified student authentication is required");
  }

  if (!record.user_id || record.user_id !== auth.userId) {
    throw new OpenWebUIError(403, "Chat does not belong to this student");
  }
}

async function postAvatarChat(
  path: string,
  auth: AvatarStudentAuth,
  chat: AvatarChatPayload,
): Promise<AvatarChatResponse> {
  if (!auth.userId || !auth.token || !config.openwebui.baseUrl) {
    throw new OpenWebUIError(0, "Avatar chat authentication or URL is missing");
  }

  const response = await fetch(`${config.openwebui.baseUrl}${path}`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${auth.token}`,
      Accept: "application/json",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ chat }),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!response.ok) {
    throw new OpenWebUIError(
      response.status,
      `Avatar chat write failed: HTTP ${response.status}`,
    );
  }

  return (await response.json()) as AvatarChatResponse;
}

/** Create an empty, student-owned chat for an avatar session. */
export async function createAvatarChat(
  auth: AvatarStudentAuth,
  title: string,
): Promise<string> {
  const result = await postAvatarChat("/api/v1/chats/new", auth, {
    title,
    models: ["gpt-live"],
    messages: [],
    history: { currentId: null, messages: {} },
  });

  checkAvatarChatOwner(result, auth);

  if (!result.id) {
    throw new OpenWebUIError(0, "Chat creation returned no ID");
  }

  return result.id;
}

/**
 * Append a finalized transcript turn.
 * Returns false for unfinished, empty or duplicate turns.
 *
 * Call this sequentially per chat to prevent concurrent updates
 * from overwriting one another.
 */
export async function appendAvatarTurn(
  auth: AvatarStudentAuth,
  chatId: string,
  turn: AvatarTranscriptTurn,
): Promise<boolean> {
  if (!turn.done || !turn.text.trim()) return false;
  if (!turn.id) throw new OpenWebUIError(0, "Turn ID is required");

  const record = (await get(
    `/api/v1/chats/${encodeURIComponent(chatId)}`,
    auth.token,
  )) as AvatarChatResponse;

  checkAvatarChatOwner(record, auth);

  if (!record.chat) {
    throw new OpenWebUIError(0, "Saved chat payload is missing");
  }

  const chat = record.chat;

  if (!chat.history) {
    throw new OpenWebUIError(0, "Saved chat has no valid history");
  }

  const history = chat.history;
  const messages = history.messages ?? {};

  // A retry must not save the same completed turn twice.
  const duplicate = Object.values(messages).some(
    (message) =>
      message.role === turn.role &&
      message.metadata?.avatarTurnId === turn.id,
  );
  if (duplicate) return false;

  const previousId = history.currentId ?? null;
  const messageId = globalThis.crypto.randomUUID();

  const message: AvatarChatMessage = {
    id: messageId,
    role: turn.role,
    content: turn.text.trim(),
    parentId: previousId,
    childrenIds: [],
    timestamp: Math.floor(Date.now() / 1000),
    metadata: { avatarTurnId: turn.id },
    ...(turn.role === "assistant"
      ? { model: chat.models?.[0] ?? "gpt-live", done: true }
      : {}),
  };

  const updatedMessages = { ...messages };

  // Link the previous message to the new message.
  if (previousId && updatedMessages[previousId]) {
    const previous = updatedMessages[previousId];
    updatedMessages[previousId] = {
      ...previous,
      childrenIds: [...new Set([...previous.childrenIds, messageId])],
    };
  }

  // Update both representations used by Open WebUI.
  updatedMessages[messageId] = message;

  const flatMessages: AvatarChatMessage[] = (chat.messages ?? []).map(
  (existing) =>
    existing.id === previousId
      ? (updatedMessages[existing.id] ?? existing)
      : existing,
  );

  await postAvatarChat(
    `/api/v1/chats/${encodeURIComponent(chatId)}`,
    auth,
    {
      ...chat,
      messages: [...flatMessages, message],
      history: {
        ...history,
        currentId: messageId,
        messages: updatedMessages,
      },
    },
  );

  return true;
}


/**
 * AV3 — Verify a student through Open WebUI.
 */

export interface VerifiedStudent {
  userId: string;
  name?: string;
}

/**
 * Validates a student's token and returns their verified identity.
 * Never trusts a student ID supplied by the browser.
 */
export async function verifyStudentToken(
  token: string,
): Promise<VerifiedStudent> {
  if (!token?.trim()) {
    throw new OpenWebUIError(401, "Student login is required");
  }

  const response = await get("/api/v1/auths/", token.trim());

  if (!response || typeof response !== "object" || Array.isArray(response)) {
    throw new OpenWebUIError(502, "Invalid authentication response");
  }

  const user = response as Record<string, unknown>;

  if (typeof user.id !== "string" || !user.id.trim()) {
    throw new OpenWebUIError(502, "Student ID missing from authentication response");
  }

  if (user.role !== "user") {
    throw new OpenWebUIError(403, "A student account is required");
  }

  return {
    userId: user.id,
    name: typeof user.name === "string" ? user.name : undefined,
  };
}


/**
 * AV3 — Authenticate an existing Open WebUI browser session.
 *
 * Only call this on the server. Never return the token to the browser.
 */
export async function verifyStudentFromCookie(
  cookieHeader: string | undefined,
): Promise<AvatarStudentAuth> {
  const tokenCookie = cookieHeader
    ?.split(";")
    .map((part) => part.trim())
    .find((part) => part.startsWith("token="));

  if (!tokenCookie) {
    throw new OpenWebUIError(401, "Student login is required");
  }

  let token: string;

  try {
    token = decodeURIComponent(
      tokenCookie.slice("token=".length),
    );
  } catch {
    throw new OpenWebUIError(401, "Invalid student login cookie");
  }

  // Validate against Open WebUI instead of trusting the cookie itself.
  const student = await verifyStudentToken(token);

  return {
    userId: student.userId,
    token,
  };
}
