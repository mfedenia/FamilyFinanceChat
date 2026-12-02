/**
 * Dynamic scenario & cast resolution for any Open WebUI model preset.
 *
 * Instructors simply create a Model in Open WebUI, paste their scenario/persona
 * prompt, attach a Knowledge Base, and toggle on the Avatar functions. No code
 * changes or CLI scripts are required.
 *
 * Resolution uses a 3-tier strategy so an exam session NEVER fails to start:
 *   1. Explicit config: `meta.avatar_config` on the Open WebUI model preset, OR
 *      an optional `<!-- avatar-config { ... } -->` JSON block in `params.system`.
 *   2. Auto-extraction (cached by SHA-256 of prompt + meta): one fast Responses
 *      API call parses `params.system` into 1..N characters (names, roles,
 *      gender→avatar/voice pool assignment, per-character topics for floor
 *      routing, and scoped personas).
 *   3. Fail-safe fallback: if extraction fails or times out, falls back cleanly
 *      to a 1-character scenario using `model.name` and the full `params.system`.
 *
 * Local dev without Open WebUI still falls back to the built-in Beckham couple
 * files in `server/prompts/couple/{tony,antonella}.md`.
 */

import { createHash } from "node:crypto";
import type { Speaker } from "../../shared/messages";
import { config } from "./config";
import {
  fetchModelPreset,
  fetchPreset,
  loadKnowledge,
  localPersona,
  NO_KNOWLEDGE,
  openWebUIConfigured,
  type ModelPreset,
  type SpouseKnowledge,
} from "./openwebui";

export type Gender = "male" | "female" | "neutral";

export interface CharacterProfile {
  id: Speaker;
  name: string;
  fullName: string;
  role: string;
  gender: Gender;
  /** Spoken name variants for instant regex routing ("Antonella", "Nella"). */
  aliases: string[];
  /** Topics belonging to this character (used by the floor decision model). */
  topics: string;
  avatarId: string;
  voice: string;
  color: string;
  /** Speak-first opening instruction; empty = wait for the adviser or lead speaker. */
  greeting: string;
  persona: string;
  knowledge: SpouseKnowledge;
}

export interface ScenarioPlan {
  modelId: string;
  title: string;
  /** Shared topics any character can answer (for multi-speaker floor routing). */
  sharedTopics: string;
  characters: CharacterProfile[];
  /** Human-readable provenance for logs and saved transcripts. */
  source: string;
}

const COLORS = ["#6ea8ff", "#e7a3d4", "#6ee7b7", "#fbbf24"];
const EXTRACT_TIMEOUT_MS = 10_000;

interface CachedExtraction {
  expiresAt: number;
  title: string;
  sharedTopics: string;
  characters: ExtractedCharacter[];
}

interface ExtractedCharacter {
  id: string;
  name: string;
  fullName: string;
  role: string;
  gender: Gender;
  aliases: string[];
  topics: string;
  avatarId?: string;
  voice?: string;
  greeting: string;
  persona: string;
}

const extractionCache = new Map<string, CachedExtraction>();

/** Clear cache (used by tests). */
export function clearScenarioCache(): void {
  extractionCache.clear();
}

function slugify(raw: string, fallback: string): string {
  const slug = raw
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 24);
  return slug || fallback;
}

function pickFromPool(pool: string[], used: Set<string>, index: number): string {
  for (const item of pool) {
    if (!used.has(item)) {
      used.add(item);
      return item;
    }
  }
  const picked = pool[index % pool.length] ?? pool[0] ?? "";
  used.add(picked);
  return picked;
}

function assignAvatarsAndVoices(
  rawChars: ExtractedCharacter[],
  knowledgeBySpeaker: Record<Speaker, SpouseKnowledge>,
  sharedKnowledge: SpouseKnowledge,
): CharacterProfile[] {
  const maxChars = config.security.maxCharactersPerSession;
  const limited = rawChars.slice(0, maxChars);
  const usedIds = new Set<string>();
  const usedAvatars = new Set<string>();
  const usedVoices = new Set<string>();

  return limited.map((c, idx) => {
    let id = slugify(c.id || c.name, `client_${idx + 1}`);
    while (usedIds.has(id)) id = `${id}_${idx + 1}`;
    usedIds.add(id);

    const gender: Gender = c.gender === "male" || c.gender === "female" ? c.gender : "neutral";
    const avatarPool = config.pools.avatars[gender];
    const voicePool = config.pools.voices[gender];
    const avatarId = c.avatarId?.trim() || pickFromPool(avatarPool, usedAvatars, idx);
    const voice = c.voice?.trim() || pickFromPool(voicePool, usedVoices, idx);
    usedAvatars.add(avatarId);
    usedVoices.add(voice);

    const name = c.name.trim() || `Client ${idx + 1}`;
    const aliases = [...new Set([name, ...(c.aliases ?? [])].map((a) => a.trim()).filter((a) => a.length >= 2))];

    return {
      id,
      name,
      fullName: c.fullName?.trim() || name,
      role: c.role?.trim() || "client",
      gender,
      aliases,
      topics: c.topics?.trim() || `${name}'s own background, accounts, goals, and feelings.`,
      avatarId,
      voice,
      color: COLORS[idx % COLORS.length]!,
      greeting: idx === 0 ? (c.greeting?.trim() || defaultGreeting(name, limited)) : "",
      persona: c.persona.trim(),
      knowledge: knowledgeBySpeaker[id] ?? sharedKnowledge,
    };
  });
}

function defaultGreeting(leadName: string, chars: ExtractedCharacter[]): string {
  if (chars.length <= 1) {
    return (
      `Say a short, natural hello to the adviser, introduce yourself as ${leadName}, and briefly mention why ` +
      "you're here today. One or two sentences, then stop and let the adviser lead."
    );
  }
  const others = chars
    .slice(1)
    .map((c) => (c.role && c.role !== "client" ? `your ${c.role} ${c.name}` : c.name))
    .join(" and ");
  return (
    `Say a short, natural hello to the adviser, introduce yourself as ${leadName} and ${others} sitting with you, ` +
    "and briefly mention why you're here today. One or two sentences, then stop and let the adviser lead."
  );
}

// ── Tier 1: Explicit config (meta.avatar_config, AVATARS: line, or tags) ────

/**
 * Check Open WebUI model tags (`avatars:1`, `avatars:2`, `avatars:3`) or a
 * simple `AVATARS: 1` line in the system prompt / description so an instructor
 * can control the exact number of avatars without writing JSON.
 */
function parseRequestedCount(preset: ModelPreset): number | null {
  const tags: unknown[] = Array.isArray(preset.meta?.tags) ? preset.meta.tags : [];
  for (const t of tags) {
    const name = typeof t === "string" ? t : typeof (t as any)?.name === "string" ? (t as any).name : "";
    const m = /^avatars?\s*[:=-]\s*([1-4])$/i.exec(name.trim());
    if (m?.[1]) return Number.parseInt(m[1], 10);
  }
  const text = `${preset.system}\n${typeof preset.meta?.description === "string" ? preset.meta.description : ""}`;
  const m = /^\s*AVATARS?\s*:\s*([1-4])\s*$/im.exec(text);
  return m?.[1] ? Number.parseInt(m[1], 10) : null;
}

/**
 * Simple one-line cast syntax in the System Prompt or Description:
 *   AVATARS: Tony (male), Antonella (female)
 *   AVATARS: Dr. Elena Vance (female)
 */
function parseSimpleAvatarsLine(preset: ModelPreset): ExtractedCharacter[] | null {
  const text = `${preset.system}\n${typeof preset.meta?.description === "string" ? preset.meta.description : ""}`;
  const m = /^\s*AVATARS?\s*:\s*(.+)$/im.exec(text);
  if (!m?.[1]) return null;
  const spec = m[1].trim();
  if (/^[1-4]$/.test(spec)) return null; // Count-only directive, handled by parseRequestedCount.
  const strippedPrompt = preset.system.replace(/^\s*AVATARS?\s*:.+$/gim, "").trim();
  const entries = spec.split(",").map((s) => s.trim()).filter(Boolean);
  if (entries.length === 0) return null;
  const characters: ExtractedCharacter[] = [];
  for (const entry of entries) {
    const gm = /^(.+?)(?:\s*\((male|female|neutral)\))?$/i.exec(entry);
    const fullName = (gm?.[1] ?? entry).trim();
    if (!fullName) continue;
    const firstName = fullName.split(/\s+/)[0] || fullName;
    const rawGender = (gm?.[2] ?? "neutral").toLowerCase();
    const gender: Gender = rawGender === "male" || rawGender === "female" ? rawGender : "neutral";
    characters.push({
      id: firstName,
      name: firstName,
      fullName,
      role: entries.length === 2 ? "spouse" : "client",
      gender,
      aliases: [firstName, fullName],
      topics: `${fullName}'s own background, accounts, goals, and feelings.`,
      greeting: "",
      persona:
        `You are ${fullName} in a live spoken financial-advising meeting. Stay in character using the scenario instructions below (ignore any text-formatting rules; speak naturally in 1–3 short sentences):\n\n${strippedPrompt}`,
    });
  }
  return characters.length > 0 ? characters : null;
}

function parseExplicitConfig(preset: ModelPreset): {
  title?: string;
  sharedTopics?: string;
  characters: ExtractedCharacter[];
} | null {
  const simple = parseSimpleAvatarsLine(preset);
  if (simple) {
    return { title: preset.name, characters: simple };
  }
  let raw: any = preset.meta?.avatar_config;
  if (!raw && preset.system) {
    const m = /<!--\s*avatar-config\s*([\s\S]*?)-->/i.exec(preset.system);
    if (m?.[1]) {
      try {
        raw = JSON.parse(m[1]);
      } catch {
        console.warn(`[scenario] invalid JSON in <!-- avatar-config --> for "${preset.id}"`);
      }
    }
  }
  if (!raw || typeof raw !== "object" || !Array.isArray(raw.characters) || raw.characters.length === 0) {
    return null;
  }
  const stripBlock = preset.system.replace(/<!--\s*avatar-config[\s\S]*?-->/gi, "").trim();
  const characters: ExtractedCharacter[] = [];
  for (const item of raw.characters) {
    if (!item || typeof item !== "object" || typeof item.name !== "string" || !item.name.trim()) continue;
    characters.push({
      id: typeof item.id === "string" ? item.id : item.name,
      name: item.name.trim(),
      fullName: typeof item.fullName === "string" ? item.fullName.trim() : item.name.trim(),
      role: typeof item.role === "string" ? item.role.trim() : "client",
      gender: item.gender === "male" || item.gender === "female" ? item.gender : "neutral",
      aliases: Array.isArray(item.aliases) ? item.aliases.filter((a: unknown) => typeof a === "string") : [],
      topics: typeof item.topics === "string" ? item.topics : "",
      avatarId: typeof item.avatarId === "string" ? item.avatarId : undefined,
      voice: typeof item.voice === "string" ? item.voice : undefined,
      greeting: typeof item.greeting === "string" ? item.greeting : "",
      persona: typeof item.persona === "string" && item.persona.trim() ? item.persona.trim() : stripBlock,
    });
  }
  if (characters.length === 0) return null;
  return {
    title: typeof raw.title === "string" ? raw.title.trim() : undefined,
    sharedTopics: typeof raw.sharedTopics === "string" ? raw.sharedTopics.trim() : undefined,
    characters,
  };
}

// ── Tier 2: Auto-extract cast from instructor's Open WebUI system prompt ────

async function extractCastWithLLM(preset: ModelPreset, forcedCount: number | null = null): Promise<{
  title: string;
  sharedTopics: string;
  characters: ExtractedCharacter[];
}> {
  const hash = createHash("sha256")
    .update(`${preset.id}\0${preset.name}\0${forcedCount ?? "auto"}\0${preset.system}`)
    .digest("hex");
  const cached = extractionCache.get(hash);
  if (cached && cached.expiresAt > Date.now()) {
    return { title: cached.title, sharedTopics: cached.sharedTopics, characters: cached.characters };
  }

  const maxChars = config.security.maxCharactersPerSession;
  const countRule = forcedCount
    ? `You MUST return EXACTLY ${forcedCount} character(s).`
    : `Include between 1 and ${maxChars} characters who are actively present in the meeting (do NOT include mentioned children/relatives who are not attending the meeting).`;
  const cleanPrompt = preset.system.replace(/^\s*AVATARS?\s*:.+$/gim, "").trim();
  const response = await fetch(config.gptlive.responsesUrl, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${config.gptlive.apiKey}`,
      "Content-Type": "application/json",
    },
    signal: AbortSignal.timeout(EXTRACT_TIMEOUT_MS),
    body: JSON.stringify({
      model: config.gptlive.responsesModel,
      instructions:
        "You extract the simulated client cast from a financial-advising role-play system prompt so a live voice/avatar app can instantiate one avatar per client character. " +
        `Return ONLY valid JSON matching this schema (no markdown fences, no commentary): ` +
        `{"title":"short meeting title","sharedTopics":"comma-separated shared topics","characters":[{"id":"lowercase_slug","name":"FirstName","fullName":"Full Name","role":"husband|wife|client|parent|etc","gender":"male|female|neutral","aliases":["nickname"],"topics":"specific topics, jobs, accounts, and concerns that belong to this character","greeting":"short 1-2 sentence spoken opening instruction for the lead speaker (empty string for others)","persona":"complete first-person SPOKEN role-play instructions for THIS character only: preserve all facts, boundaries, and personality, adapt any text-chat rules for live voice (1-3 natural spoken sentences), and ALWAYS answer naturally when spoken to"}]}. ` +
        `${countRule} ` +
        "If the prompt describes a single client, return 1 character. Preserve all numerical facts and behavioral rules.",
      input: [
        {
          role: "user",
          content: `Open WebUI model name: "${preset.name}"\n\nSystem prompt:\n${cleanPrompt.slice(0, 24_000)}`,
        },
      ],
      max_output_tokens: 2_500,
      reasoning: { effort: "low" },
    }),
  });
  if (!response.ok) {
    throw new Error(`cast extractor HTTP ${response.status}: ${(await response.text()).slice(0, 200)}`);
  }
  const body = (await response.json()) as {
    output?: { type?: string; content?: { type?: string; text?: string }[] }[];
  };
  const rawText = body.output
    ?.filter((o) => o.type === "message")
    .flatMap((o) => o.content ?? [])
    .find((c) => c.type === "output_text")
    ?.text?.trim();
  if (!rawText) throw new Error("cast extractor returned empty output");

  // Strip accidental markdown code fences if present.
  const jsonText = rawText.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();
  const parsed = JSON.parse(jsonText) as {
    title?: unknown;
    sharedTopics?: unknown;
    characters?: unknown;
  };
  if (!Array.isArray(parsed.characters) || parsed.characters.length === 0) {
    throw new Error("cast extractor returned no characters");
  }

  const characters: ExtractedCharacter[] = [];
  for (const item of parsed.characters) {
    if (!item || typeof item !== "object") continue;
    const c = item as Record<string, unknown>;
    const name = typeof c.name === "string" && c.name.trim() ? c.name.trim() : "";
    if (!name) continue;
    const persona =
      typeof c.persona === "string" && c.persona.trim()
        ? c.persona.trim()
        : `You are ${name}. Stay in character using the scenario below:\n\n${preset.system}`;
    characters.push({
      id: typeof c.id === "string" ? c.id : name,
      name,
      fullName: typeof c.fullName === "string" && c.fullName.trim() ? c.fullName.trim() : name,
      role: typeof c.role === "string" && c.role.trim() ? c.role.trim() : "client",
      gender: c.gender === "male" || c.gender === "female" ? c.gender : "neutral",
      aliases: Array.isArray(c.aliases) ? c.aliases.filter((a): a is string => typeof a === "string") : [],
      topics: typeof c.topics === "string" ? c.topics : "",
      greeting: typeof c.greeting === "string" ? c.greeting : "",
      persona,
    });
  }
  if (characters.length === 0) throw new Error("cast extractor produced no valid characters");

  const result = {
    title: typeof parsed.title === "string" && parsed.title.trim() ? parsed.title.trim() : preset.name,
    sharedTopics:
      typeof parsed.sharedTopics === "string" && parsed.sharedTopics.trim()
        ? parsed.sharedTopics.trim()
        : "financial goals, retirement, budget, debts, insurance, estate planning",
    characters,
  };

  extractionCache.set(hash, {
    ...result,
    expiresAt: Date.now() + config.security.scenarioCacheTtlMs,
  });
  return result;
}

// ── Built-in Beckham scenario (local dev & legacy preset support) ───────────

export function buildBeckhamScenario(
  modelId: string,
  tonyPersona: string,
  antonellaPersona: string,
  tonyKnowledge: SpouseKnowledge,
  antonellaKnowledge: SpouseKnowledge,
  source: string,
): ScenarioPlan {
  return {
    modelId,
    title: "The Beckhams",
    sharedTopics:
      "retirement goals, Bradley and college, Alana, Max, wills and estate planning, life and long-term care insurance, budget, debts, the house",
    source,
    characters: [
      {
        id: "tony",
        name: "Tony",
        fullName: "Tony Beckham",
        role: "husband",
        gender: "male",
        aliases: ["Tony"],
        topics:
          "Tony: his UW-Milwaukee job and salary, his freelance website business, his Wisconsin Retirement System pension, his unused 403(b) and 457, his brokerage account of green energy funds, his hobbies (gambling, cars, hunting, skiing), his high risk tolerance, his parents' heart disease, the Vail timeshare, the homeowners insurance.",
        avatarId: config.couple.tony.avatarId,
        voice: config.couple.tony.voice,
        color: COLORS[0]!,
        greeting:
          "Say a short, slightly nervous hello to the adviser, introduce yourself as Tony and your wife " +
          "Antonella sitting next to you, and say you're here because you finally want to get your " +
          "finances sorted out. One or two sentences, then stop and let the adviser lead.",
        persona: tonyPersona,
        knowledge: tonyKnowledge,
      },
      {
        id: "antonella",
        name: "Antonella",
        fullName: "Antonella Beckham",
        role: "wife",
        gender: "female",
        aliases: ["Antonella", "Nella"],
        topics:
          "Antonella: her Rockwell job, salary and bonus, her 401(k) and catch-up contributions, her variable annuity, her low risk tolerance, her father Giacomo, stepmother Pamela and the foundation, any inheritance from her family, her feelings about Rita.",
        avatarId: config.couple.antonella.avatarId,
        voice: config.couple.antonella.voice,
        color: COLORS[1]!,
        greeting: "",
        persona: antonellaPersona,
        knowledge: antonellaKnowledge,
      },
    ],
  };
}

// ── Public entry point ──────────────────────────────────────────────────────

/**
 * Load a complete, ready-to-run `ScenarioPlan` for any Open WebUI `modelId`.
 */
export async function loadScenario(modelId: string = config.openwebui.familyModel): Promise<ScenarioPlan> {
  const effectiveModelId = modelId.trim() || config.openwebui.familyModel;

  // Legacy per-spouse env override (COUPLE_OPENWEBUI_MODEL_TONY + _ANTONELLA)
  // when running the default Beckham model.
  if (openWebUIConfigured() && effectiveModelId === config.openwebui.familyModel) {
    const { tonyModel, antonellaModel } = config.openwebui;
    const [tony, antonella] = await Promise.all([fetchPreset(tonyModel), fetchPreset(antonellaModel)]);
    const [tonyKnowledge, antonellaKnowledge] = await Promise.all([
      loadKnowledge(tony.knowledge),
      loadKnowledge(antonella.knowledge),
    ]);
    return buildBeckhamScenario(
      effectiveModelId,
      tony.system,
      antonella.system,
      tonyKnowledge,
      antonellaKnowledge,
      `Open WebUI presets ${tonyModel}, ${antonellaModel}`,
    );
  }

  // Primary production path: load ANY scenario directly from Open WebUI.
  if (config.openwebui.baseUrl && config.openwebui.apiKey) {
    const preset = await fetchModelPreset(effectiveModelId);
    if (!preset) {
      // Local fallback only for default Beckham model if Open WebUI doesn't have it yet.
      if (effectiveModelId === "family-beckham") {
        return buildBeckhamScenario(
          effectiveModelId,
          localPersona("tony"),
          localPersona("antonella"),
          NO_KNOWLEDGE,
          NO_KNOWLEDGE,
          "local files",
        );
      }
      throw new Error(`Open WebUI has no model preset "${effectiveModelId}"`);
    }

    const sharedKnowledge = preset.knowledge.length > 0 ? await loadKnowledge(preset.knowledge) : NO_KNOWLEDGE;

    // Fast path for the built-in Beckham preset if it has no explicit avatar_config
    // and we want deterministic Beckham routing without spending an extractor call.
    if (effectiveModelId === "family-beckham" && !preset.meta?.avatar_config && !/<!--\s*avatar-config/i.test(preset.system)) {
      return buildBeckhamScenario(
        effectiveModelId,
        localPersona("tony"),
        localPersona("antonella"),
        sharedKnowledge,
        sharedKnowledge,
        sharedKnowledge.collections.length > 0
          ? `Open WebUI preset ${effectiveModelId} + local Beckham personas`
          : `local Beckham personas (${effectiveModelId})`,
      );
    }

    if (!preset.system) {
      throw new Error(
        `Open WebUI preset "${effectiveModelId}" has no system prompt — add scenario instructions in Workspace → Models (and ensure OPENWEBUI_API_KEY belongs to an admin/owner).`,
      );
    }

    // Tier 1: explicit config in meta.avatar_config or <!-- avatar-config -->
    const explicit = parseExplicitConfig(preset);
    if (explicit) {
      const characters = assignAvatarsAndVoices(explicit.characters, {}, sharedKnowledge);
      return {
        modelId: effectiveModelId,
        title: explicit.title || preset.name,
        sharedTopics: explicit.sharedTopics || "financial goals, retirement, budget, debts, insurance, estate planning",
        characters,
        source: `Open WebUI preset ${effectiveModelId} (explicit avatar_config)`,
      };
    }

    // Tier 2: auto-extract characters & routing from the instructor's system prompt
    const forcedCount = parseRequestedCount(preset);
    try {
      const extracted = await extractCastWithLLM(preset, forcedCount);
      const rawChars = forcedCount ? extracted.characters.slice(0, forcedCount) : extracted.characters;
      const characters = assignAvatarsAndVoices(rawChars, {}, sharedKnowledge);
      return {
        modelId: effectiveModelId,
        title: extracted.title,
        sharedTopics: extracted.sharedTopics,
        characters,
        source: `Open WebUI preset ${effectiveModelId} (auto-extracted ${characters.length} character${characters.length === 1 ? "" : "s"})`,
      };
    } catch (err) {
      // Tier 3: fail-safe single-character fallback — NEVER crash an exam!
      console.warn(
        `[scenario] auto-extraction failed for "${effectiveModelId}" (${err instanceof Error ? err.message : err}) — falling back to single-avatar mode`,
      );
      const fallbackChar: ExtractedCharacter = {
        id: slugify(preset.name, "client"),
        name: preset.name,
        fullName: preset.name,
        role: "client",
        gender: "neutral",
        aliases: [preset.name],
        topics: "all topics",
        greeting: "",
        persona: preset.system,
      };
      const characters = assignAvatarsAndVoices([fallbackChar], {}, sharedKnowledge);
      return {
        modelId: effectiveModelId,
        title: preset.name,
        sharedTopics: "all topics",
        characters,
        source: `Open WebUI preset ${effectiveModelId} (single-avatar fallback)`,
      };
    }
  }

  // Offline local dev (no Open WebUI configured) → built-in Beckham couple.
  return buildBeckhamScenario(
    effectiveModelId,
    localPersona("tony"),
    localPersona("antonella"),
    NO_KNOWLEDGE,
    NO_KNOWLEDGE,
    "local files",
  );
}
