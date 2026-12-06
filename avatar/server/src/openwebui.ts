/**
 * Everything the avatar takes from, or gives back to, FamilyFinanceChat's
 * Open WebUI. Public REST API only: nothing in Open WebUI is changed
 * (COMPATIBILITY_POLICY). Endpoints checked against Open WebUI v0.13.4 source.
 *
 *  1. Model presets: any scenario model in Open WebUI (Workspace → Models).
 *     Its `name`, `params.system`, `meta.knowledge`, and optional
 *     `meta.avatar_config` drive the avatar session dynamically.
 *  2. Knowledge (step 1): the knowledge bases and files attached to that
 *     preset (`meta.knowledge`). Their text is loaded once, at meeting start,
 *     into each character's startup instructions.
 *  3. Retrieval (step 2): when GPT-Live delegates a turn ("hmm, let me
 *     think…"), the question goes to Open WebUI's own retrieval endpoint over
 *     the same collections.
 *  4. Chat write-back: when the meeting ends, the transcript is saved (with
 *     retries) as an ordinary Open WebUI chat owned by the student, so it
 *     shows in their sidebar and in the grading dashboard's extraction.
 *
 * Keys: presets, knowledge and retrieval use OPENWEBUI_API_KEY (the preset
 * owner's or an admin's: Open WebUI strips `params` for read-only users). The
 * chat write-back and model-access check use the STUDENT's token.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { Speaker } from "../../shared/messages";
import { config } from "./config";

const PRESET_TIMEOUT_MS = 8_000;
const MODEL_LIST_TIMEOUT_MS = 20_000;
const KNOWLEDGE_TIMEOUT_MS = 15_000;
/** Open WebUI pages knowledge file lists; it caps non-admin pages at 30. */
const KNOWLEDGE_PAGE_LIMIT = 30;
const WRITE_BACK_ATTEMPTS = 3;
const WRITE_BACK_BASE_DELAY_MS = 400;

/** One character's knowledge, as loaded at meeting start. */
export interface SpouseKnowledge {
  /** Full text of the attached files, for the startup instructions ("" = none). */
  text: string;
  /** Vector collections to search on a delegated turn (empty = no retrieval). */
  collections: string[];
  /** File names loaded, for logs and the transcript. */
  files: string[];
  /** True when the text was cut to fit the instructions budget. */
  truncated: boolean;
  /**
   * Full text of every attached Knowledge Base file kept in memory as a
   * zero-latency, rate-limit-proof fallback if Open WebUI's external reranker
   * returns 0 chunks or times out during an exam.
   */
  rawFiles?: { name: string; content: string }[];
}

export interface Personas {
  text: Record<Speaker, string>;
  knowledge: Record<Speaker, SpouseKnowledge>;
  /** Human-readable description of where the personas came from. */
  source: string;
}

export const NO_KNOWLEDGE: SpouseKnowledge = { text: "", collections: [], files: [], truncated: false };

export function openWebUIConfigured(): boolean {
  const o = config.openwebui;
  return Boolean(o.baseUrl && o.apiKey && o.tonyModel && o.antonellaModel);
}

async function owui(
  path: string,
  init: { token?: string; method?: string; body?: unknown; timeoutMs?: number } = {},
): Promise<{ status: number; ok: boolean; data: any; text: string }> {
  const response = await fetch(`${config.openwebui.baseUrl}${path}`, {
    method: init.method ?? "GET",
    headers: {
      Authorization: `Bearer ${init.token ?? config.openwebui.apiKey}`,
      ...(init.body !== undefined ? { "Content-Type": "application/json" } : {}),
    },
    body: init.body !== undefined ? JSON.stringify(init.body) : undefined,
    signal: AbortSignal.timeout(init.timeoutMs ?? PRESET_TIMEOUT_MS),
  });
  const text = await response.text();
  let data: any = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  return { status: response.status, ok: response.ok, data, text };
}

/** Retry transient 5xx / network errors on exam-critical write-back calls. */
async function withRetry<T>(label: string, fn: () => Promise<T>): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 1; attempt <= WRITE_BACK_ATTEMPTS; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      // Do not retry 4xx client/auth errors.
      if (/HTTP 4\d\d/.test(msg) || attempt === WRITE_BACK_ATTEMPTS) break;
      const delay = WRITE_BACK_BASE_DELAY_MS * 2 ** (attempt - 1);
      console.warn(`[openwebui] ${label} attempt ${attempt} failed (${msg}) — retrying in ${delay}ms`);
      await new Promise((r) => setTimeout(r, delay));
    }
  }
  throw lastErr;
}

// ── 1. Model Presets & Access Control ───────────────────────────────────────

/** A preset's `meta.knowledge` entry, as the chat pipeline reads it. */
export interface KnowledgeRef {
  id?: string;
  type?: string;
  name?: string;
  /** Legacy entries name their vector collections directly. */
  collection_name?: string;
  collection_names?: string[];
}

export interface ModelPreset {
  id: string;
  name: string;
  system: string;
  knowledge: KnowledgeRef[];
  meta: Record<string, any>;
}

/**
 * Fetch a model preset from Open WebUI (admin/owner key). Returns null when
 * the model does not exist (404 / null body); throws on network or HTTP error.
 */
export async function fetchModelPreset(modelId: string): Promise<ModelPreset | null> {
  const r = await owui(`/api/v1/models/model?id=${encodeURIComponent(modelId)}`);
  if (r.status === 404 || (r.ok && !r.data?.id)) return null;
  if (!r.ok) throw new Error(`Open WebUI preset "${modelId}" → HTTP ${r.status}: ${r.text.slice(0, 200)}`);
  const system = typeof r.data.params?.system === "string" ? r.data.params.system.trim() : "";
  const knowledge = Array.isArray(r.data.meta?.knowledge) ? (r.data.meta.knowledge as KnowledgeRef[]) : [];
  const meta = r.data.meta && typeof r.data.meta === "object" ? (r.data.meta as Record<string, any>) : {};
  const name = typeof r.data.name === "string" && r.data.name.trim() ? r.data.name.trim() : modelId;
  return { id: String(r.data.id), name, system, knowledge, meta };
}

/**
 * Verify that the signed-in student is permitted to access `modelId` in Open
 * WebUI. Checks the fast DB-backed `/api/v1/models/model?id=...` endpoint
 * first (~20ms) and only falls back to `/api/models` (which can be slow when
 * Open WebUI refreshes upstream providers) if the model isn't a custom preset.
 */
export async function userCanAccessModel(token: string, modelId: string): Promise<boolean> {
  // Fast path: custom model presets enforce read access directly on this route.
  const direct = await owui(`/api/v1/models/model?id=${encodeURIComponent(modelId)}`, {
    token,
    timeoutMs: PRESET_TIMEOUT_MS,
  });
  if (direct.ok && direct.data?.id === modelId) return true;
  if (direct.status === 401 || direct.status === 403) return false;

  // Fallback for base models or older Open WebUI versions.
  const r = await owui("/api/models", { token, timeoutMs: MODEL_LIST_TIMEOUT_MS });
  if (!r.ok) {
    throw new Error(`Open WebUI model access check failed (HTTP ${r.status})`);
  }
  const list: unknown[] = Array.isArray(r.data?.data) ? r.data.data : Array.isArray(r.data) ? r.data : [];
  return list.some((m: any) => m && typeof m.id === "string" && m.id === modelId);
}

/** One preset: system prompt + attached knowledge. Throws with a message a person can act on. */
export async function fetchPreset(modelId: string): Promise<{ system: string; knowledge: KnowledgeRef[] }> {
  const preset = await fetchModelPreset(modelId);
  if (!preset) throw new Error(`Open WebUI has no model preset "${modelId}"`);
  if (!preset.system) {
    throw new Error(
      `Open WebUI preset "${modelId}" returned no system prompt: it has none, or OPENWEBUI_API_KEY ` +
        "cannot read it (Open WebUI hides it from read-only users; use the owner's or an admin's key).",
    );
  }
  return { system: preset.system, knowledge: preset.knowledge };
}

/** Kept for callers that only need the prompt. */
export async function fetchPresetSystem(modelId: string): Promise<string> {
  return (await fetchPreset(modelId)).system;
}

export function localPersona(who: "tony" | "antonella"): string {
  return readFileSync(fileURLToPath(new URL(`../prompts/couple/${who}.md`, import.meta.url)), "utf8").trim();
}

/**
 * Fetch only `meta.knowledge` from a preset (e.g. `family-beckham`). Returns []
 * if the preset does not exist or cannot be reached, so local dev without that
 * preset still starts cleanly.
 */
async function fetchPresetKnowledgeRefs(modelId: string): Promise<KnowledgeRef[]> {
  try {
    const preset = await fetchModelPreset(modelId);
    if (!preset) {
      console.warn(`[openwebui] family preset "${modelId}" not found (HTTP 404) — running without Open WebUI knowledge`);
      return [];
    }
    return preset.knowledge;
  } catch (err) {
    console.warn(`[openwebui] could not read knowledge from "${modelId}": ${err instanceof Error ? err.message : err}`);
    return [];
  }
}

/**
 * Legacy Beckham persona loader (kept for backward compatibility with existing
 * tests and COUPLE_OPENWEBUI_MODEL_TONY / _ANTONELLA setups).
 */
export async function loadPersonas(familyModel: string = config.openwebui.familyModel): Promise<Personas> {
  if (openWebUIConfigured()) {
    const { tonyModel, antonellaModel } = config.openwebui;
    const [tony, antonella] = await Promise.all([fetchPreset(tonyModel), fetchPreset(antonellaModel)]);
    const [tonyKnowledge, antonellaKnowledge] = await Promise.all([
      loadKnowledge(tony.knowledge),
      loadKnowledge(antonella.knowledge),
    ]);
    return {
      text: { tony: tony.system, antonella: antonella.system },
      knowledge: { tony: tonyKnowledge, antonella: antonellaKnowledge },
      source: `Open WebUI presets ${tonyModel}, ${antonellaModel}`,
    };
  }
  const text: Record<Speaker, string> = { tony: localPersona("tony"), antonella: localPersona("antonella") };
  if (config.openwebui.baseUrl && config.openwebui.apiKey && familyModel) {
    const refs = await fetchPresetKnowledgeRefs(familyModel);
    const shared = refs.length > 0 ? await loadKnowledge(refs) : NO_KNOWLEDGE;
    return {
      text,
      knowledge: { tony: shared, antonella: shared },
      source: shared.collections.length > 0 ? `local files + Open WebUI knowledge (${familyModel})` : "local files",
    };
  }
  return {
    text,
    knowledge: { tony: NO_KNOWLEDGE, antonella: NO_KNOWLEDGE },
    source: "local files",
  };
}

// ── 2. Knowledge (loaded once, into the instructions) ───────────────────────

interface KnowledgeFile {
  id: string;
  name: string;
}

async function knowledgeBaseFiles(kbId: string): Promise<KnowledgeFile[]> {
  const files: KnowledgeFile[] = [];
  for (let page = 1; page < 100; page++) {
    const r = await owui(
      `/api/v1/knowledge/${encodeURIComponent(kbId)}/files?page=${page}&limit=${KNOWLEDGE_PAGE_LIMIT}`,
      { timeoutMs: KNOWLEDGE_TIMEOUT_MS },
    );
    if (!r.ok) throw new Error(`Open WebUI knowledge base "${kbId}" → HTTP ${r.status}: ${r.text.slice(0, 200)}`);
    const items: any[] = Array.isArray(r.data?.items) ? r.data.items : [];
    for (const f of items) {
      if (typeof f?.id === "string") files.push({ id: f.id, name: String(f.filename ?? f.meta?.name ?? f.id) });
    }
    const total = typeof r.data?.total === "number" ? r.data.total : files.length;
    if (items.length === 0 || files.length >= total) break;
  }
  return files;
}

async function fileText(fileId: string): Promise<string> {
  const r = await owui(`/api/v1/files/${encodeURIComponent(fileId)}/data/content`, { timeoutMs: KNOWLEDGE_TIMEOUT_MS });
  if (!r.ok) throw new Error(`Open WebUI file "${fileId}" → HTTP ${r.status}: ${r.text.slice(0, 200)}`);
  return typeof r.data?.content === "string" ? r.data.content.trim() : "";
}

/**
 * The preset's knowledge: the collections retrieval will search, and the
 * files' text for the instructions, cut to OPENWEBUI_KNOWLEDGE_MAX_CHARS
 * (GPT-Live caps startup instructions at 16,384 tokens, persona included).
 * Whatever is cut is still reachable through retrieval.
 */
export async function loadKnowledge(refs: KnowledgeRef[]): Promise<SpouseKnowledge> {
  if (refs.length === 0) return NO_KNOWLEDGE;
  const collections = new Set<string>();
  const files = new Map<string, KnowledgeFile>();
  for (const ref of refs) {
    // Same mapping as Open WebUI's own retrieval (retrieval/utils.py):
    // a knowledge base's collection is its id; a single file's is file-<id>.
    if (ref.collection_name) collections.add(ref.collection_name);
    for (const c of ref.collection_names ?? []) collections.add(c);
    if (!ref.id) continue;
    if (ref.type === "file") {
      collections.add(`file-${ref.id}`);
      files.set(ref.id, { id: ref.id, name: ref.name ?? ref.id });
    } else if (ref.type === "collection" || !ref.type) {
      collections.add(ref.id);
      for (const f of await knowledgeBaseFiles(ref.id)) files.set(f.id, f);
    }
  }

  const max = config.openwebui.knowledgeMaxChars;
  const parts: string[] = [];
  const rawFiles: { name: string; content: string }[] = [];
  let used = 0;
  let truncated = false;
  for (const f of files.values()) {
    const body = await fileText(f.id);
    if (!body) continue;
    rawFiles.push({ name: f.name, content: body });
    if (truncated) continue;
    const block = `### ${f.name}\n${body}`;
    const room = max - used;
    if (room <= 200) {
      truncated = true;
      continue;
    }
    if (block.length > room) {
      parts.push(`${block.slice(0, room)}\n[…cut; ask the backend for the rest]`);
      used = max;
      truncated = true;
      continue;
    }
    parts.push(block);
    used += block.length + 2;
  }
  return {
    text: parts.join("\n\n"),
    collections: [...collections],
    files: [...files.values()].map((f) => f.name),
    truncated,
    rawFiles,
  };
}

// ── 3. Retrieval (per delegated turn) ───────────────────────────────────────

export interface Chunk {
  text: string;
  source: string;
  score: number | null;
}

function parseChunks(data: any): Chunk[] {
  const docs: unknown[] = data?.documents?.[0] ?? [];
  const metas: any[] = data?.metadatas?.[0] ?? [];
  const scores: unknown[] = data?.distances?.[0] ?? [];
  return docs
    .map((d, i) => ({
      text: typeof d === "string" ? d.trim() : "",
      source: String(metas[i]?.name ?? metas[i]?.source ?? "knowledge"),
      score: typeof scores[i] === "number" ? (scores[i] as number) : null,
    }))
    .filter((c) => c.text);
}

/**
 * Open WebUI's own vector search over the collections: POST /api/v1/retrieval/
 * query/collection. Uses `hybrid: false` and `r: 0` so spoken queries always
 * get the top-k vector hits in a single pass without being zeroed out by the
 * hybrid reranker or relevance threshold.
 */
export async function queryKnowledge(collections: string[], query: string, timeoutMs: number): Promise<Chunk[]> {
  if (collections.length === 0 || !query.trim()) return [];
  const k = config.openwebui.retrievalTopK;
  const r = await owui("/api/v1/retrieval/query/collection", {
    method: "POST",
    body: { collection_names: collections, query, k, r: 0, hybrid: false },
    timeoutMs,
  });
  if (!r.ok) throw new Error(`Open WebUI retrieval → HTTP ${r.status}: ${r.text.slice(0, 200)}`);
  return parseChunks(r.data);
}

const STOP_WORDS = new Set([
  "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were", "have", "has", "had",
  "can", "could", "would", "should", "what", "which", "who", "how", "when", "where", "why", "about",
  "from", "into", "just", "right", "now", "kind", "some", "any", "not", "but", "yes", "yeah", "okay",
  "um", "uh", "like", "tell", "know", "think", "really", "very", "more", "than", "also", "then",
]);

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9$%]+/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 2 && !STOP_WORDS.has(w));
}

/**
 * Local in-memory passage search over the Open WebUI Knowledge Base files.
 * Used as an exam-safe fallback whenever Open WebUI's retrieval endpoint
 * returns 0 chunks (e.g., external reranker rate limits) or times out.
 */
export function searchLocalKnowledge(
  rawFiles: { name: string; content: string }[] | undefined,
  query: string,
  topK = config.openwebui.retrievalTopK,
): Chunk[] {
  if (!rawFiles || rawFiles.length === 0 || !query.trim()) return [];
  const qTokens = [...new Set(tokenize(query))];
  if (qTokens.length === 0) return [];

  const CHUNK_SIZE = 1_200;
  const OVERLAP = 200;
  const scored: Chunk[] = [];

  for (const file of rawFiles) {
    const clean = file.content.replace(/\s+/g, " ").trim();
    for (let start = 0; start < clean.length; start += CHUNK_SIZE - OVERLAP) {
      const slice = clean.slice(start, start + CHUNK_SIZE);
      const lower = slice.toLowerCase();
      let score = 0;
      let matched = 0;
      for (const tok of qTokens) {
        if (lower.includes(tok)) {
          matched += 1;
          // Longer/more-specific terms (e.g. "rockwell", "401k", "special") score higher.
          score += 1 + Math.min(tok.length, 10) * 0.15;
        }
      }
      if (matched > 0) {
        // Bonus when multiple query terms co-occur in the same passage.
        score += matched * matched * 0.5;
        scored.push({ text: slice, source: `${file.name} (local-kb)`, score: +score.toFixed(2) });
      }
      if (start + CHUNK_SIZE >= clean.length) break;
    }
  }

  return scored.sort((a, b) => (b.score ?? 0) - (a.score ?? 0)).slice(0, topK);
}

// ── 4. Chat write-back ──────────────────────────────────────────────────────

export interface OpenWebUIUser {
  id: string;
  name: string;
  email: string;
}

/**
 * Who a student token belongs to. GET /api/v1/auths/ accepts only a browser
 * session token (v0.13 refuses API keys there with 403), so an API key —
 * fine for chats/new — comes back as `null` identity rather than an error.
 * Throws when the token is rejected outright.
 */
export async function whoAmI(token: string): Promise<OpenWebUIUser | null> {
  const r = await owui("/api/v1/auths/", { token });
  if (r.status === 403) return null;
  if (!r.ok || typeof r.data?.id !== "string") {
    throw new Error(`Open WebUI did not accept the student's sign-in (HTTP ${r.status}) — sign in to Open WebUI again`);
  }
  return { id: r.data.id, name: String(r.data.name ?? ""), email: String(r.data.email ?? "") };
}

const IGNORED_HISTORY_PATTERNS = [
  /^\[started avatar meeting\]$/i,
  /^\[open avatar meeting\]$/i,
  /^start face-to-face avatar meeting$/i,
  /^talk to .+ face to face$/i,
];

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Fetch the active conversation branch of an existing Open WebUI chat as
 * plain lines ("Adviser: ...", "<Character>: ...") so a new avatar call can
 * continue seamlessly from earlier text turns or a previous call.
 * Returns [] if the chat has no prior dialogue or cannot be fetched.
 */
export async function fetchChatHistory(
  token: string,
  chatId: string,
  speakerNames: string[] = ["Tony", "Antonella"],
  maxChars = 8_000,
): Promise<string[]> {
  try {
    const r = await owui(`/api/v1/chats/${encodeURIComponent(chatId)}`, {
      token,
      timeoutMs: PRESET_TIMEOUT_MS,
    });
    if (!r.ok || !r.data?.chat) return [];
    const chat = r.data.chat as Record<string, any>;
    const history = chat.history as Record<string, any> | undefined;
    const map = history?.messages as Record<string, any> | undefined;

    let rawMessages: any[] = [];
    if (map && typeof map === "object" && typeof history?.currentId === "string" && map[history.currentId]) {
      const seen = new Set<string>();
      let cursor: string | null = history.currentId;
      while (cursor && !seen.has(cursor) && map[cursor]) {
        seen.add(cursor);
        const node: Record<string, any> = map[cursor];
        rawMessages.push(node);
        cursor = typeof node.parentId === "string" ? node.parentId : null;
      }
      rawMessages.reverse();
    } else if (Array.isArray(chat.messages)) {
      rawMessages = chat.messages;
    }

    const namePrefixRe =
      speakerNames.length > 0
        ? new RegExp(`^(${speakerNames.map(escapeRegex).join("|")})\\s*:`, "i")
        : null;

    const lines: string[] = [];
    let skipNextAssistant = false;
    for (const m of rawMessages) {
      if (!m || (m.role !== "user" && m.role !== "assistant")) continue;
      const text = typeof m.content === "string" ? m.content.trim() : "";
      if (!text) continue;
      if (m.role === "user" && IGNORED_HISTORY_PATTERNS.some((re) => re.test(text))) {
        // Also skip the text model's automatic reply to a button-click trigger
        // (e.g. "Start face-to-face avatar meeting") so the avatar doesn't
        // hallucinate prior conversation that never happened.
        skipNextAssistant = true;
        continue;
      }
      if (m.role === "assistant" && skipNextAssistant) {
        skipNextAssistant = false;
        continue;
      }
      skipNextAssistant = false;
      if (m.role === "user") {
        lines.push(`Adviser: ${text}`);
      } else if (namePrefixRe?.test(text)) {
        lines.push(text);
      } else {
        lines.push(`Client: ${text}`);
      }
    }

    // Keep the most recent turns within the character budget.
    const kept: string[] = [];
    let total = 0;
    for (let i = lines.length - 1; i >= 0; i--) {
      const line = lines[i]!;
      if (total + line.length > maxChars && kept.length > 0) break;
      kept.push(line);
      total += line.length + 1;
    }
    return kept.reverse();
  } catch {
    return [];
  }
}

/** Save a chat document under the token's owner (with retries); returns the new chat id. */
export async function createChat(token: string, chat: Record<string, unknown>, tags: string[] = []): Promise<string> {
  const id = await withRetry("chats/new", async () => {
    const r = await owui("/api/v1/chats/new", { token, method: "POST", body: { chat }, timeoutMs: KNOWLEDGE_TIMEOUT_MS });
    if (!r.ok || typeof r.data?.id !== "string") {
      throw new Error(`Open WebUI chats/new → HTTP ${r.status}: ${r.text.slice(0, 200)}`);
    }
    return r.data.id as string;
  });
  for (const name of tags) {
    // Best effort: a tag is a convenience for finding avatar meetings.
    await owui(`/api/v1/chats/${encodeURIComponent(id)}/tags`, { token, method: "POST", body: { name } }).catch(() => {});
  }
  return id;
}

/**
 * Append or incrementally sync a session's messages into an existing Open WebUI
 * chat (GET /api/v1/chats/{id} then POST /api/v1/chats/{id}), chaining them
 * onto `history.currentId` and rebuilding the flat `messages` list to match the
 * active branch.
 *
 * When `sessionId` is supplied, any messages already written by the same avatar
 * session (`metadata.avatarSessionId === sessionId`) are replaced in place from
 * their original anchor parent so incremental turn-by-turn saves and retries
 * never duplicate messages and preserve merged `user -> assistant` alternation.
 * Retries on transient failures so exam transcripts are never lost.
 */
export async function appendToChat(
  token: string,
  chatId: string,
  buildMessages: (ctx: { parentId: string | null; parentRole: string | null }) => Array<{
    id: string;
    parentId: string | null;
    childrenIds: string[];
    role: string;
  }>,
  tags: string[] = [],
  sessionId?: string,
): Promise<string> {
  await withRetry(`chats/${chatId}`, async () => {
    const existing = await owui(`/api/v1/chats/${encodeURIComponent(chatId)}`, {
      token,
      timeoutMs: KNOWLEDGE_TIMEOUT_MS,
    });
    if (!existing.ok || !existing.data?.chat) {
      throw new Error(`Open WebUI GET chats/${chatId} → HTTP ${existing.status}: ${existing.text.slice(0, 200)}`);
    }
    const chat = existing.data.chat as Record<string, any>;
    const history = (chat.history && typeof chat.history === "object" ? chat.history : {}) as Record<string, any>;
    const historyMessages: Record<string, any> =
      history.messages && typeof history.messages === "object" ? { ...history.messages } : {};

    let parentId: string | null = null;
    let foundSessionMessages = false;

    if (sessionId) {
      const sessionMsgIds = new Set<string>();
      for (const [id, m] of Object.entries(historyMessages)) {
        if (m && typeof m === "object" && m.metadata?.avatarSessionId === sessionId) {
          sessionMsgIds.add(id);
        }
      }
      if (sessionMsgIds.size > 0) {
        foundSessionMessages = true;
        // Locate the first message of this session (whose parent is outside this session).
        let anchorId: string | null = null;
        for (const id of sessionMsgIds) {
          const pid = typeof historyMessages[id]?.parentId === "string" ? historyMessages[id].parentId : null;
          if (!pid || !sessionMsgIds.has(pid)) {
            anchorId = pid;
            break;
          }
        }
        for (const id of sessionMsgIds) {
          delete historyMessages[id];
        }
        if (anchorId && historyMessages[anchorId]) {
          const anchor = historyMessages[anchorId];
          const children = Array.isArray(anchor.childrenIds)
            ? anchor.childrenIds.filter((cid: unknown) => typeof cid === "string" && !sessionMsgIds.has(cid))
            : [];
          historyMessages[anchorId] = { ...anchor, childrenIds: children };
        }
        parentId = anchorId;
      }
    }

    if (!foundSessionMessages) {
      parentId = typeof history.currentId === "string" ? history.currentId : null;
      if (!parentId && Array.isArray(chat.messages) && chat.messages.length > 0) {
        const tail = chat.messages.at(-1);
        if (typeof tail?.id === "string") parentId = tail.id;
      }
    }

    const parentMsg = parentId ? historyMessages[parentId] : null;
    const parentRole = typeof parentMsg?.role === "string" ? parentMsg.role : null;

    const added = buildMessages({ parentId: parentMsg ? parentId : null, parentRole });
    if (added.length === 0) return;

    if (parentMsg && parentId) {
      const children = Array.isArray(parentMsg.childrenIds) ? [...parentMsg.childrenIds] : [];
      if (!children.includes(added[0]!.id)) children.push(added[0]!.id);
      historyMessages[parentId] = { ...parentMsg, childrenIds: children };
    }
    for (const m of added) {
      historyMessages[m.id] = m;
    }

    const currentId = added.at(-1)!.id;
    // Walk the active branch back to the root so `chat.messages` matches `history`.
    const branch: any[] = [];
    const seen = new Set<string>();
    let cursor: string | null = currentId;
    while (cursor && !seen.has(cursor) && historyMessages[cursor]) {
      seen.add(cursor);
      const node: Record<string, any> = historyMessages[cursor];
      branch.push(node);
      cursor = typeof node.parentId === "string" ? node.parentId : null;
    }
    branch.reverse();

    const updatedChat = {
      ...chat,
      history: {
        ...history,
        messages: historyMessages,
        currentId,
      },
      messages: branch,
    };

    const saved = await owui(`/api/v1/chats/${encodeURIComponent(chatId)}`, {
      token,
      method: "POST",
      body: { chat: updatedChat },
      timeoutMs: KNOWLEDGE_TIMEOUT_MS,
    });
    if (!saved.ok) {
      throw new Error(`Open WebUI POST chats/${chatId} → HTTP ${saved.status}: ${saved.text.slice(0, 200)}`);
    }
  });
  for (const name of tags) {
    await owui(`/api/v1/chats/${encodeURIComponent(chatId)}/tags`, { token, method: "POST", body: { name } }).catch(
      () => {},
    );
  }
  return chatId;
}

// ── 5. Automatic suggestion-prompt sync for avatar-enabled models ───────────

const AVATAR_FUNCTION_IDS = new Set(["avatar_banner", "talk_with_avatar"]);
const AVATAR_PROMPT_RE = /^(start face-to-face avatar meeting|talk to .+ face to face|talk to the avatar|\[open avatar meeting\])$/i;

function hasAvatarFunction(meta: Record<string, any> | undefined): boolean {
  if (!meta) return false;
  const filters = Array.isArray(meta.filterIds) ? meta.filterIds : [];
  const actions = Array.isArray(meta.actionIds) ? meta.actionIds : [];
  return [...filters, ...actions].some((id) => typeof id === "string" && AVATAR_FUNCTION_IDS.has(id));
}

function hasAvatarSuggestionPrompt(meta: Record<string, any> | undefined): boolean {
  const prompts = Array.isArray(meta?.suggestion_prompts) ? meta.suggestion_prompts : [];
  return prompts.some(
    (p: any) => p && typeof p.content === "string" && AVATAR_PROMPT_RE.test(p.content.trim()),
  );
}

/**
 * Ensure every Open WebUI model with `avatar_banner` or `talk_with_avatar`
 * enabled has a one-click "Talk face to face" suggestion prompt on its blank
 * New Chat screen. Idempotent and preserves all existing model fields.
 * Returns the IDs of models that were updated.
 */
export async function syncAvatarSuggestionPrompts(): Promise<string[]> {
  if (!config.openwebui.baseUrl || !config.openwebui.apiKey) return [];
  const listRes = await owui("/api/v1/models/list", { timeoutMs: PRESET_TIMEOUT_MS });
  if (!listRes.ok) return [];
  const rawList: unknown[] = Array.isArray(listRes.data?.items)
    ? listRes.data.items
    : Array.isArray(listRes.data)
      ? listRes.data
      : [];

  const updated: string[] = [];
  for (const item of rawList) {
    if (!item || typeof item !== "object") continue;
    const summary = item as Record<string, any>;
    const id = typeof summary.id === "string" ? summary.id : "";
    if (!id) continue;
    if (!hasAvatarFunction(summary.meta) || hasAvatarSuggestionPrompt(summary.meta)) continue;

    // Fetch the full model record so params/access_grants/meta are preserved verbatim.
    const fullRes = await owui(`/api/v1/models/model?id=${encodeURIComponent(id)}`, { timeoutMs: PRESET_TIMEOUT_MS });
    if (!fullRes.ok || !fullRes.data?.id) continue;
    const full = fullRes.data as Record<string, any>;
    const meta = full.meta && typeof full.meta === "object" ? { ...full.meta } : {};
    if (!hasAvatarFunction(meta) || hasAvatarSuggestionPrompt(meta)) continue;

    const people =
      (typeof meta.avatar_members === "string" && meta.avatar_members.trim()) ||
      (typeof full.name === "string" && full.name.trim()) ||
      id;
    const existingPrompts = Array.isArray(meta.suggestion_prompts) ? meta.suggestion_prompts : [];
    meta.suggestion_prompts = [
      {
        title: [
          `🎥 Talk to ${people} face to face`,
          "Opens the video meeting right away — speak out loud, then press End or × to save here",
        ],
        content: "Start face-to-face avatar meeting",
      },
      ...existingPrompts,
    ];

    const form = {
      id: full.id,
      base_model_id: full.base_model_id,
      name: full.name,
      meta,
      params: full.params ?? {},
      access_grants: full.access_grants ?? [],
      is_active: full.is_active ?? true,
    };
    const saveRes = await owui("/api/v1/models/model/update", {
      method: "POST",
      body: form,
      timeoutMs: PRESET_TIMEOUT_MS,
    });
    if (saveRes.ok) {
      updated.push(id);
      console.log(`[openwebui] added avatar suggestion prompt to model "${id}"`);
    }
  }

  if (updated.length > 0) {
    // Refresh Open WebUI's in-memory model list cache.
    await owui("/api/models", { timeoutMs: PRESET_TIMEOUT_MS }).catch(() => {});
  }
  return updated;
}
