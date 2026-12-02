/**
 * Env-driven configuration. One `.env` at the repo root (or `avatar/.env`)
 * feeds everything — the browser never sees any of it.
 *
 * GPT-Live is generally available; the model defaults to `gpt-live-1.1`.
 */

import { fileURLToPath } from "node:url";

// Loaded before anything reads process.env. Two files, both optional:
// this app's own .env, then the FamilyFinanceChat repo's main .env (the one
// Open WebUI's compose stack uses), so OPENAI_API_KEY, LIVEAVATAR_API_KEY etc.
// can live in one place. A variable already set — in the shell, or by the
// first file — is never overridden. Deployed environments use real env vars.
for (const file of ["../../.env", "../../../.env"]) {
  try {
    process.loadEnvFile(fileURLToPath(new URL(file, import.meta.url)));
  } catch {
    /* missing file — fine */
  }
}

const env = (name: string, fallback = ""): string =>
  (process.env[name] ?? fallback).trim();

const envInt = (name: string, fallback: number, min = 1): number => {
  const raw = env(name);
  if (!raw) return fallback;
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) && n >= min ? n : fallback;
};

const envBool = (name: string, fallback: boolean): boolean => {
  const raw = env(name).toLowerCase();
  if (!raw) return fallback;
  if (["1", "true", "yes", "on"].includes(raw)) return true;
  if (["0", "false", "no", "off"].includes(raw)) return false;
  return fallback;
};

const envList = (name: string, fallback: string[]): string[] => {
  const raw = env(name);
  if (!raw) return fallback;
  const items = raw.split(",").map((s) => s.trim()).filter(Boolean);
  return items.length > 0 ? items : fallback;
};

const openwebuiBaseUrl = env("OPENWEBUI_BASE_URL").replace(/\/+$/, "");

// Default LiveAvatar public avatar IDs (William & Helen are verified active
// public LiveAvatar IDs; operators can override pools via env vars).
const DEFAULT_MALE_AVATAR = env("TONY_AVATAR_ID", "a4991f42-d211-4581-9631-639f7fe7c635");
const DEFAULT_FEMALE_AVATAR = env("ANTONELLA_AVATAR_ID", "0cbed480-e2e3-453e-a85d-3cd69b97e2b2");

export const config = {
  port: envInt("PORT", 8787, 1),

  liveavatar: {
    apiUrl: env("LIVEAVATAR_API_URL", "https://api.liveavatar.com").replace(/\/+$/, ""),
    apiKey: env("LIVEAVATAR_API_KEY"),
    /** Optional — empty means "pick the first public avatar" (liveavatar.ts). */
    avatarId: env("LIVEAVATAR_AVATAR_ID"),
  },

  gptlive: {
    apiKey: env("OPENAI_API_KEY"),
    model: env("GPT_LIVE_MODEL", "gpt-live-1.1"),
    voice: env("GPT_LIVE_VOICE", "marin"),
    responsesModel: env("GPT_LIVE_RESPONSES_MODEL", "gpt-5.4-nano"),
    /** Overridable only so tests can point at a local stand-in. */
    responsesUrl: env("RESPONSES_URL", "https://api.openai.com/v1/responses"),
    debug: envBool("GPT_LIVE_DEBUG", false),
  },

  /** Multi-speaker floor routing & default avatar/voice pools. */
  couple: {
    decisionModel: env("DECISION_MODEL", "gpt-6-luna"),
    decisionsUrl: env("DECISIONS_URL", "https://api.openai.com/v1/decisions"),
    tony: {
      avatarId: DEFAULT_MALE_AVATAR,
      voice: env("TONY_VOICE", "cedar"),
    },
    antonella: {
      avatarId: DEFAULT_FEMALE_AVATAR,
      voice: env("ANTONELLA_VOICE", "marin"),
    },
  },

  /**
   * Pools used when auto-extracting characters from an instructor-created Open
   * WebUI scenario preset that does not specify explicit avatar/voice IDs.
   */
  pools: {
    avatars: {
      male: envList("AVATAR_POOL_MALE", [DEFAULT_MALE_AVATAR]),
      female: envList("AVATAR_POOL_FEMALE", [DEFAULT_FEMALE_AVATAR]),
      neutral: envList("AVATAR_POOL_NEUTRAL", [DEFAULT_FEMALE_AVATAR, DEFAULT_MALE_AVATAR]),
    },
    voices: {
      male: envList("VOICE_POOL_MALE", ["cedar", "ash", "echo", "verse"]),
      female: envList("VOICE_POOL_FEMALE", ["marin", "coral", "shimmer", "sage"]),
      neutral: envList("VOICE_POOL_NEUTRAL", ["sage", "marin", "cedar", "coral"]),
    },
  },

  /**
   * Production safety & exam guardrails.
   */
  security: {
    /**
     * When true, /api/couple/start requires a valid Open WebUI user token.
     * Defaults to true whenever OPENWEBUI_BASE_URL is configured (can be
     * disabled with REQUIRE_AUTH=false for local testing).
     */
    requireAuth: envBool("REQUIRE_AUTH", Boolean(openwebuiBaseUrl)),
    /**
     * When true (and a student token is present), verify the student can
     * actually see the requested model in Open WebUI's /api/models before
     * starting a session. Prevents students accessing hidden exam models.
     */
    enforceModelAccess: envBool("ENFORCE_MODEL_ACCESS", Boolean(openwebuiBaseUrl)),
    /** Maximum concurrent live avatar sessions across all students. */
    maxConcurrentSessions: envInt("MAX_CONCURRENT_SESSIONS", 20, 1),
    /** Maximum characters (LiveAvatar streams) allowed in one scenario (default 4). */
    maxCharactersPerSession: envInt("MAX_CHARACTERS_PER_SESSION", 4, 1),
    /** Hard cap on session length (default 30 minutes) to protect billing & exam windows. */
    maxSessionDurationMs: envInt("MAX_SESSION_MINUTES", 30, 1) * 60_000,
    /** Warning sent to browser before hard cap (default 2 minutes). */
    sessionWarningBeforeEndMs: envInt("SESSION_WARNING_SECONDS", 120, 10) * 1_000,
    /** No mic audio for this long → reap the session (default 120s). */
    idleTimeoutMs: envInt("IDLE_TIMEOUT_SECONDS", 120, 15) * 1_000,
    /** Lifetime of a single-use WebSocket ticket minted on /start (default 60s). */
    wsTicketTtlMs: envInt("WS_TICKET_TTL_SECONDS", 60, 10) * 1_000,
    /** How long auto-extracted scenario cast plans are cached in memory (default 10 min). */
    scenarioCacheTtlMs: envInt("SCENARIO_CACHE_MINUTES", 10, 1) * 60_000,
    /**
     * How often to ensure every avatar-enabled Open WebUI model has a one-click
     * "Talk face to face" suggestion prompt (0 = disabled, default 60s).
     */
    syncSuggestionPromptsMs: envInt("SYNC_SUGGESTION_PROMPTS_SECONDS", 60, 0) * 1_000,
  },

  /**
   * Where each meeting's transcript is saved locally when it ends.
   * Text only — no audio is ever written.
   */
  transcripts: {
    dir: env("TRANSCRIPTS_DIR", fileURLToPath(new URL("../../transcripts", import.meta.url))),
    studentId: env("STUDENT_ID", "local-test-student"),
    studentName: env("STUDENT_NAME", "Local Test Student"),
    studentEmail: env("STUDENT_EMAIL", "local-test@example.invalid"),
  },

  openwebui: {
    baseUrl: openwebuiBaseUrl,
    apiKey: env("OPENWEBUI_API_KEY"),
    /** Optional legacy per-spouse preset IDs (kept for backward compatibility). */
    tonyModel: env("COUPLE_OPENWEBUI_MODEL_TONY"),
    antonellaModel: env("COUPLE_OPENWEBUI_MODEL_ANTONELLA"),
    knowledgeMaxChars: envInt("OPENWEBUI_KNOWLEDGE_MAX_CHARS", 32_000, 1_000),
    retrievalTimeoutMs: envInt("OPENWEBUI_RETRIEVAL_TIMEOUT_MS", 10_000, 500),
    retrievalTopK: envInt("OPENWEBUI_RETRIEVAL_TOP_K", 5, 1),
    studentToken: env("OPENWEBUI_STUDENT_TOKEN"),
    familyModel: env("COUPLE_OPENWEBUI_FAMILY_MODEL", "family-beckham"),
  },

  ackDelayMs: env("GPT_LIVE_ACK_DELAY_MS") === "" ? null : Number(env("GPT_LIVE_ACK_DELAY_MS")),
};

/**
 * Names of required vars that are missing. Checked at boot (a warning) and at
 * `/api/couple/start` (a 500 naming them) — not a crash, so `pnpm dev` works
 * before the `.env` is filled in and the failure explains itself.
 */
export function missingConfig(): string[] {
  const required: [string, string][] = [
    ["LIVEAVATAR_API_KEY", config.liveavatar.apiKey],
    ["OPENAI_API_KEY", config.gptlive.apiKey],
  ];
  return required.filter(([, value]) => !value).map(([name]) => name);
}
