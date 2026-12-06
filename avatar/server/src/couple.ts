/**
 * Generalized N-speaker avatar meeting (1 to 4 characters, 1 student adviser).
 *
 * Each character is a full GPT-Live session driving its own LiveAvatar LITE
 * session.
 *
 *   - 1 character: direct full-duplex voice mode (no floor-decision API, no
 *     audio gating — minimal latency and cost).
 *   - 2+ characters: all hear the adviser so everyone follows the conversation,
 *     and a FLOOR gate decides who speaks:
 *       * naming a character skips the decision model entirely;
 *       * otherwise a fast decision model (gpt-6-luna via Decisions API) picks
 *         who answers and whether another character should chime in;
 *       * only the floor holder's audio reaches its avatar; other characters'
 *         output is dropped and they receive silent context about what was said;
 *       * direct character-to-character handoffs ("Antonella, what do you think?")
 *         transfer the floor cleanly.
 */

import { randomUUID } from "node:crypto";
import type WebSocket from "ws";
import type { ServerMessage, Speaker, Turn } from "../../shared/messages";
import { config } from "./config";
import { GptLiveBridge, type GptLiveEvents } from "./gptlive";
import type { StartedSession } from "./liveavatar";
import { MediaServerLeg } from "./mediaServer";
import {
  appendToChat,
  createChat,
  queryKnowledge,
  searchLocalKnowledge,
  type Chunk,
  type OpenWebUIUser,
  type SpouseKnowledge,
} from "./openwebui";
import type { LiveSession } from "./registry";
import type { CharacterProfile, ScenarioPlan } from "./scenario";
import { TranscriptRecorder } from "./transcript";

const MEDIA_READY_TIMEOUT_MS = 15_000;

// Floor timing (multi-speaker mode).
const DECISION_THROTTLE_MS = 500;
const DECISION_MIN_WORDS = 3;
const DECISION_WAIT_MS = 1_200;
const CONTINUING_MS = 800;
const DECISION_TIMEOUT_MS = 4_000;
/**
 * If the floor winner hasn't produced any voiced audio this long after the
 * adviser finished speaking, nudge it once so the meeting never freezes in
 * awkward silence (common when a text-oriented prompt makes GPT-Live overly
 * hesitant to speak).
 */
const SILENCE_NUDGE_MS = 1_600;

// Barge-in.
const YIELD_GRACE_MS = 600;
const YIELD_QUIET_MS = 350;
const YIELD_STALE_MS = 6_000;
const INTERRUPT_COOLDOWN_MS = 1_000;

const HISTORY_LINES = 12;
const BARGE_IN_WORDS = 3;
const BACKCHANNEL_WINDOW_MS = 1_500;
const MAX_HANDOFFS = 2;
const VOICED_RMS = 0.01;
const CHIME_IN_THRESHOLD = 0.6;
/**
 * GPT-Live's `session.commentary.append` caps payloads at 500 tokens server-side.
 * Keep formatted retrieval snippets safely under ~300 tokens (~1,200 chars).
 */
const MAX_COMMENTARY_CHARS = 1_200;

function isVoiced(audioB64: string): boolean {
  const buf = Buffer.from(audioB64, "base64");
  const n = Math.floor(buf.length / 2);
  if (!n) return false;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = buf.readInt16LE(i * 2) / 32768;
    sum += v * v;
  }
  return Math.sqrt(sum / n) > VOICED_RMS;
}

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function meetingRules(p: CharacterProfile, all: CharacterProfile[]): string {
  if (all.length <= 1) {
    return (
      `\n\nYou are ${p.fullName} in a live spoken meeting with a financial adviser (a student practising client advising). ` +
      "Keep every reply brief, natural, and conversational — usually 1 to 2 short sentences (under 35 words). Never give long monologues, lists, or markdown; let the adviser ask follow-up questions. " +
      "Never give financial advice or coach the student. Do not produce backchannel interjections while the adviser is speaking."
    );
  }
  const others = all.filter((c) => c.id !== p.id);
  const otherList = others.map((c) => (c.role && c.role !== "client" ? `${c.name} (${c.role})` : c.name)).join(" and ");
  const otherNames = others.map((c) => c.name).join(" or ");
  return `

You are in this meeting together with ${otherList}, who is sitting next to you and has their own voice. Rules for a multi-person spoken conversation:
- Keep every reply brief and conversational — usually 1 to 2 short sentences (under 35 words). Never volunteer everything at once or give long monologues; let the adviser ask follow-up questions.
- Answer when the adviser speaks to you, says your name, or asks about your own job, accounts, health, role, or feelings.
- If the question is clearly meant for ${otherNames}, or is about their job or accounts, stay quiet and keep listening.
- If a question is for everyone, answer briefly for yourself only.
- Do not produce backchannel interjections (like "mm-hmm" or "right") while anyone is speaking.
- You will receive notes in parentheses telling you what another client said. Treat them as things you heard in the room. You can agree, add to, or gently disagree, but never repeat what they already said.
- If a note says someone else answered instead of you, your own reply was not heard: do not continue or repeat it.`;
}

function knowledgeBlock(k: SpouseKnowledge): string {
  if (!k.text) return "";
  return (
    `\n\nYour own records (from the course case files). These are facts you know; use them when asked, ` +
    `in your own words, and do not recite them:\n\n${k.text}`
  );
}

function priorContextBlock(priorHistory: string[]): string {
  if (priorHistory.length === 0) return "";
  return (
    `\n\nConversation so far in this meeting (from earlier text chat or an earlier part of this call). ` +
    `You ALREADY know everything discussed below — continue naturally from here and do NOT re-introduce yourself:\n\n` +
    priorHistory.join("\n\n")
  );
}

const CONTINUATION_GREETING =
  "You are continuing an ongoing conversation with the financial adviser from the conversation history above. " +
  "Do NOT re-introduce yourself. Say one short, natural sentence picking up where you left off " +
  "(for example, checking in or asking what they'd like to look at next).";

function delegationPolicy(p: CharacterProfile, all: CharacterProfile[]): string {
  const others = all.filter((c) => c.id !== p.id).map((c) => c.name);
  const otherClause = others.length > 0 ? `; questions meant for ${others.join(" or ")}` : "";
  return `

Delegation policy
Backend tools: a search of your case files (accounts, policies, documents, family details).
Delegate to the backend when: the adviser asks for a specific figure, date, account, policy or detail that is not already in what you know above, or you are unsure of it.
Do not delegate when: the answer is already in what you know above; small talk; feelings and opinions; acknowledgements${otherClause}.
Delegate to the backend before giving an answer that depends on backend work. Do not guess the result while waiting. While you wait, make one short, natural thinking sound, the way ${p.name} would ("hmm, let me think", "uh, hold on") — never say you are checking a computer or a file.`;
}

function responsesInstructions(p: CharacterProfile): string {
  return (
    `You are the background reasoning for ${p.fullName}, a simulated financial-advising client ` +
    `in a live spoken role-play (the person speaking is a student adviser). When the live voice ` +
    `hands you a turn, reply ONLY with what ${p.name} would say aloud: 1 to 2 brief, natural ` +
    `spoken sentences (under 35 words total), directly answering only what was asked — no lists, ` +
    `no formatting, no dumping extra facts the adviser didn't ask for. Never give financial advice, ` +
    `never coach the student, never invent facts beyond the persona and records below.\n\n` +
    p.persona
  );
}

/**
 * Format top retrieved Open WebUI / local-KB snippets directly into a compact
 * commentary string (<500 tokens) so GPT-Live speaks the answer natively
 * without an extra text-model round trip.
 */
function formatRetrievedCommentary(p: CharacterProfile, chunks: Chunk[]): string {
  if (chunks.length === 0) {
    return (
      `No extra details were found beyond what you already know. ` +
      `Answer from your own records above, or say plainly that ${p.name} would need to check at home.`
    );
  }
  const header =
    `Facts from your case records (answer the adviser naturally in your own words; never mention records or files):\n`;
  const maxPerChunk = 360;
  const parts: string[] = [];
  let used = header.length;
  for (const c of chunks.slice(0, 3)) {
    const clean = c.text.replace(/\s+/g, " ").trim().slice(0, maxPerChunk);
    if (!clean) continue;
    const line = `- ${clean}`;
    if (used + line.length + 1 > MAX_COMMENTARY_CHARS) {
      const room = MAX_COMMENTARY_CHARS - used - 1;
      if (room > 60) parts.push(line.slice(0, room));
      break;
    }
    parts.push(line);
    used += line.length + 1;
  }
  return (header + parts.join("\n")).slice(0, MAX_COMMENTARY_CHARS);
}

/**
 * Did a character just hand the floor to another? True when the last sentence
 * names the other character and asks them something or invites them in.
 */
export function handsOffTo(text: string, otherName: string): boolean {
  const sentences = text.trim().split(/(?<=[.!?])\s+/).filter(Boolean);
  const last = (sentences.at(-1) ?? "").toLowerCase();
  if (!new RegExp(`\\b${escapeRegex(otherName.toLowerCase())}\\b`).test(last)) return false;
  return (
    /\?\s*$/.test(last) ||
    /\b(what do you think|tell (them|him|her)|you (tell|explain)|go ahead|your turn|back me up)\b/.test(last)
  );
}

/**
 * A short acknowledgement over a speaking character ("mm-hmm", "okay", "right"):
 * under three words and no question mark.
 */
export function isBackchannel(text: string): boolean {
  const t = text.trim();
  return t.length > 0 && !t.includes("?") && t.split(/\s+/).length < BARGE_IN_WORDS;
}

/** Names the adviser used, latest wins: "Tony, ... Antonella?" → "antonella". */
export function namedSpeaker(text: string, characters: Pick<CharacterProfile, "id" | "aliases">[]): Speaker | null {
  let best: { who: Speaker; at: number } | null = null;
  for (const c of characters) {
    if (c.aliases.length === 0) continue;
    const re = new RegExp(`\\b(${c.aliases.map(escapeRegex).join("|")})\\b`, "gi");
    for (const m of text.matchAll(re)) {
      if (!best || (m.index ?? 0) > best.at) best = { who: c.id, at: m.index ?? 0 };
    }
  }
  return best?.who ?? null;
}

// ── Floor decisions: OpenAI Decisions API ───────────────────────────────────

export interface SpeakerDecision {
  speaker: Speaker;
  chimeIn: boolean;
  probabilities: Partial<Record<Speaker, number>>;
}

function buildDecisionContext(scenario: ScenarioPlan): string {
  const cast = scenario.characters.map((c) => `${c.fullName} (${c.role})`).join(" and ");
  return (
    `A spoken role-play: a student adviser is meeting simulated client(s): ${cast}. The adviser speaks; one character answers.\n` +
    `Shared topics (any can answer; prefer who has spoken less recently, or who would feel most strongly): ${scenario.sharedTopics}.\n` +
    `If the adviser addresses a character by name, or says "you" right after that character spoke, it is for that character. ` +
    `Short acknowledgements and follow-ups ("okay", "and how much is that?") go to whoever spoke last.`
  );
}

/** The request body, exported so tests can check it without a network. */
export function decisionRequest(
  scenario: ScenarioPlan,
  history: string[],
  latest: string,
  lastSpeaker: Speaker | null,
) {
  const lastChar = lastSpeaker ? scenario.characters.find((c) => c.id === lastSpeaker) : null;
  return {
    model: config.couple.decisionModel,
    input: [
      { role: "developer", content: [{ type: "input_text", text: buildDecisionContext(scenario) }] },
      {
        role: "user",
        content: [
          {
            type: "input_text",
            text:
              `Recent conversation:\n${history.join("\n") || "(just started)"}\n\n` +
              `Last client to speak: ${lastChar ? lastChar.name : "nobody yet"}\n` +
              `Adviser's latest words: "${latest}"`,
          },
        ],
      },
    ],
    questions: [
      {
        type: "choice",
        name: "speaker",
        instructions: "Which client character should answer the adviser's latest words?",
        choices: scenario.characters.map((c) => ({
          value: c.id,
          description: c.topics || `${c.name} (${c.role})`,
        })),
      },
      {
        type: "predicate",
        name: "chime_in",
        instructions:
          "After that character answers, would another character naturally add one brief reaction, because they clearly disagree or the topic is emotional and shared? Usually not.",
      },
    ],
  };
}

type DecisionAnswer = {
  type?: string;
  name?: string;
  choice?: unknown;
  probability?: number;
  probabilities?: { value?: unknown; probability?: number }[];
};

/** Read the two answers; null when the speaker answer is missing or invalid. */
export function parseDecision(
  body: { answers?: DecisionAnswer[] },
  validSpeakers: readonly Speaker[],
): SpeakerDecision | null {
  const allowed = new Set(validSpeakers);
  const answers = body.answers ?? [];
  const who = answers.find((a) => a.name === "speaker");
  if (!who || who.type !== "choice" || typeof who.choice !== "string" || !allowed.has(who.choice)) return null;
  const probabilities: Partial<Record<Speaker, number>> = {};
  for (const p of who.probabilities ?? []) {
    if (typeof p.value === "string" && allowed.has(p.value) && typeof p.probability === "number") {
      probabilities[p.value] = p.probability;
    }
  }
  const chime = answers.find((a) => a.name === "chime_in");
  const chimeIn =
    chime?.type === "predicate" && typeof chime.probability === "number" && chime.probability >= CHIME_IN_THRESHOLD;
  return { speaker: who.choice, chimeIn, probabilities };
}

async function decideSpeaker(
  scenario: ScenarioPlan,
  history: string[],
  latest: string,
  lastSpeaker: Speaker | null,
): Promise<SpeakerDecision | null> {
  const response = await fetch(config.couple.decisionsUrl, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${config.gptlive.apiKey}`,
      "Content-Type": "application/json",
    },
    signal: AbortSignal.timeout(DECISION_TIMEOUT_MS),
    body: JSON.stringify(decisionRequest(scenario, history, latest, lastSpeaker)),
  });
  if (!response.ok) {
    throw new Error(`Decisions API HTTP ${response.status}: ${(await response.text()).slice(0, 200)}`);
  }
  return parseDecision(
    (await response.json()) as { answers?: DecisionAnswer[] },
    scenario.characters.map((c) => c.id),
  );
}

function formatProbabilities(p: Partial<Record<Speaker, number>>, speakerIds: Speaker[]): string {
  return speakerIds
    .filter((s) => typeof p[s] === "number")
    .map((s) => `${s} ${Math.round(p[s]! * 100)}%`)
    .join(" / ");
}

/** One character: a GPT-Live bridge and the LiveAvatar it drives. */
class Participant implements GptLiveEvents {
  readonly bridge: GptLiveBridge;
  readonly media: MediaServerLeg;
  ready = false;
  lastVoicedAt: number | null = null;
  readonly retrieval: boolean;

  constructor(
    readonly profile: CharacterProfile,
    readonly upstream: StartedSession,
    private readonly meeting: CoupleSession,
    allCharacters: CharacterProfile[],
    priorHistory: string[] = [],
  ) {
    const log = (msg: string) => meeting.log(`${profile.name}: ${msg}`);
    this.media = new MediaServerLeg(upstream.wsUrl, log);
    this.retrieval = profile.knowledge.collections.length > 0;
    const greeting =
      priorHistory.length > 0 && profile.greeting ? CONTINUATION_GREETING : profile.greeting;
    this.bridge = new GptLiveBridge(this, log, {
      instructions:
        profile.persona +
        knowledgeBlock(profile.knowledge) +
        priorContextBlock(priorHistory) +
        meetingRules(profile, allCharacters) +
        (this.retrieval ? delegationPolicy(profile, allCharacters) : ""),
      greeting,
      voice: profile.voice,
      responsesInstructions: responsesInstructions(profile),
      tools: false,
      delegation: this.retrieval ? "client" : "responses",
    });
  }

  get who(): Speaker {
    return this.profile.id;
  }

  forward(audioB64: string, voiced = isVoiced(audioB64)): boolean {
    if (voiced) this.lastVoicedAt = Date.now();
    this.media.speak(audioB64);
    return voiced;
  }

  onReady(): void {
    this.ready = true;
    this.meeting.onParticipantReady();
  }
  onAudio(audioB64: string): void {
    this.meeting.onParticipantAudio(this, audioB64);
  }
  onTurn(turn: Turn): void {
    this.meeting.onParticipantTurn(this, turn);
  }
  onUserTurnStarted(): void {
    this.meeting.onAdviserStarted(this);
  }
  onClientDelegation(delegationId: string): void {
    void this.meeting.onDelegation(this, delegationId);
  }
  onToolCall(): Record<string, unknown> {
    return { shown: false, error: "no tools in this session" };
  }
  onError(message: string): void {
    this.meeting.log(`${this.profile.name}: error: ${message}`);
    this.meeting.emit({ type: "error", message: `${this.profile.name}: ${message}` });
  }
}

export class CoupleSession implements LiveSession {
  readonly sessionId = randomUUID();
  readonly stopToken = randomUUID();
  readonly createdAt = Date.now();
  lastActivityAt = Date.now();
  readonly ownerUserId: string | null;

  /** Map of speaker ID → Participant. */
  readonly participants: Record<Speaker, Participant> = {};
  /** Alias kept for backward compatibility with existing tests/callers. */
  get spouses(): Record<Speaker, Participant> {
    return this.participants;
  }

  readonly speakerIds: Speaker[];
  private readonly isMulti: boolean;
  private readonly ear: Speaker;

  /** Set once the meeting has been saved as an Open WebUI chat (at stop). */
  openWebUIChatId: string | null = null;

  private frontend: WebSocket | null = null;
  private stopping = false;
  private readyEmitted = false;
  private readonly history: string[] = [];
  private adviserNow = "";
  private readonly searches = new Map<string, Promise<Chunk[]>>();

  // ── floor state ──
  private floor: Speaker | null;
  private floorSource = "greeting";
  private lastSpeaker: Speaker | null = null;
  private lastDecisionProbs: Partial<Record<Speaker, number>> = {};
  private round = 0;
  private held: Record<Speaker, string[]> = {};
  private firstHeld: Speaker | null = null;
  private holdTimer: NodeJS.Timeout | null = null;
  private decideTimer: NodeJS.Timeout | null = null;
  private decisionSeq = 0;
  private decidedText = "";
  private latestAdviserText = "";
  private lastDecisionAt = 0;
  private chimeIn = false;
  private chimedRound = -1;
  private readonly spokeThisRound = new Set<Speaker>();
  private readonly suppressedThisRound = new Set<Speaker>();

  // ── silence-recovery nudge ──
  private nudgeTimer: NodeJS.Timeout | null = null;
  private adviserDoneThisRound = false;
  private nudgedRound = -1;

  // ── barge-in ──
  private interruptWatch: NodeJS.Timeout | null = null;
  private lastInterruptAt: number | null = null;

  // ── handoffs ──
  private handoffs = 0;

  // ── duration guardrails ──
  private warningTimer: NodeJS.Timeout | null = null;
  private maxDurationTimer: NodeJS.Timeout | null = null;

  // ── transcript ──
  readonly transcript = new TranscriptRecorder();
  /** Active Open WebUI chat ID once created or targeted (used for incremental updates). */
  private activeChatId: string | null = null;
  /** Whether we have already attached the ["avatar"] tag to `activeChatId`. */
  private chatTagged = false;
  /** Serialized background queue for incremental transcript persistence. */
  private checkpointQueue: Promise<void> = Promise.resolve();
  /** Coalesces rapid turn completions while a checkpoint is already running. */
  private checkpointScheduled = false;
  /** Monotonic version bumped whenever the transcript changes. */
  private transcriptVersion = 0;
  private savedOpenWebUIVersion = -1;
  private readonly startedAt = new Date();

  constructor(
    readonly scenario: ScenarioPlan,
    upstreams: Record<Speaker, StartedSession>,
    private readonly onDead: (sessionId: string, reason?: string) => void,
    private readonly student: { token: string; user: OpenWebUIUser | null } | null = null,
    private readonly targetChatId: string | null = null,
    priorHistory: string[] = [],
  ) {
    if (scenario.characters.length === 0) {
      throw new Error("ScenarioPlan must have at least one character");
    }
    this.ownerUserId = student?.user?.id ?? null;
    this.speakerIds = scenario.characters.map((c) => c.id);
    this.isMulti = this.speakerIds.length > 1;
    this.ear = this.speakerIds[0]!;
    this.floor = this.speakerIds[0]!;
    for (const line of priorHistory.slice(-HISTORY_LINES)) this.pushHistory(line);
    for (const c of scenario.characters) {
      const up = upstreams[c.id];
      if (!up) throw new Error(`Missing upstream LiveAvatar session for character "${c.id}"`);
      this.participants[c.id] = new Participant(c, up, this, scenario.characters, priorHistory);
      this.held[c.id] = [];
    }
  }

  get upstreamIds(): string[] {
    return this.speakerIds.map((id) => this.participants[id]!.upstream.sessionId);
  }

  start(): void {
    // Hard exam/billing duration cap + advance warning.
    const maxMs = config.security.maxSessionDurationMs;
    const warnBefore = config.security.sessionWarningBeforeEndMs;
    if (maxMs > warnBefore) {
      const mins = Math.max(1, Math.round(warnBefore / 60_000));
      this.warningTimer = setTimeout(() => {
        if (this.stopping) return;
        this.emit({
          type: "warning",
          message: `This avatar meeting will end automatically in ${mins} minute${mins === 1 ? "" : "s"} and save your transcript.`,
        });
      }, maxMs - warnBefore);
      this.warningTimer.unref();
    }
    this.maxDurationTimer = setTimeout(() => {
      if (this.stopping) return;
      this.log("max session duration reached — ending meeting");
      this.emit({ type: "warning", message: "Maximum meeting duration reached — saving transcript." });
      this.onDead(this.sessionId, "max_duration");
    }, maxMs);
    this.maxDurationTimer.unref();

    for (const participant of Object.values(this.participants)) {
      void this.runLeg(`${participant.profile.name} media server`, () => participant.media.run());
      void this.runLeg(`${participant.profile.name} GPT-Live`, async () => {
        if (!(await participant.media.waitUntilReady(MEDIA_READY_TIMEOUT_MS))) {
          this.emit({
            type: "error",
            message: `${participant.profile.name}'s avatar could not be reached — please try starting again`,
          });
          return;
        }
        await participant.bridge.run();
      });
    }
  }

  async stop(reason = "stopped"): Promise<void> {
    if (this.stopping) return;
    this.stopping = true;
    for (const t of [
      this.holdTimer,
      this.decideTimer,
      this.nudgeTimer,
      this.interruptWatch,
      this.warningTimer,
      this.maxDurationTimer,
    ]) {
      if (t) clearTimeout(t);
    }
    await Promise.all(Object.values(this.participants).map((p) => p.bridge.close()));
    for (const p of Object.values(this.participants)) p.media.close();
    this.frontend = null;
    // Wait for any in-flight incremental checkpoint before running the final flush.
    await this.checkpointQueue;
    this.openWebUIChatId = await this.saveToOpenWebUI();
    this.saveTranscript(reason, this.openWebUIChatId);
  }

  /**
   * Queue an incremental checkpoint after a completed turn so transcripts survive
   * unexpected server crashes (OOM / SIGKILL / power loss) in addition to normal
   * disconnects. Serialized and coalesced so live audio is never blocked.
   */
  private scheduleCheckpoint(): void {
    if (this.stopping || this.checkpointScheduled) return;
    this.checkpointScheduled = true;
    this.checkpointQueue = this.checkpointQueue
      .then(async () => {
        this.checkpointScheduled = false;
        if (this.stopping) return;
        await this.flushCheckpoint();
      })
      .catch((err: unknown) => {
        this.checkpointScheduled = false;
        this.log(`incremental transcript checkpoint failed: ${err instanceof Error ? err.message : err}`);
      });
  }

  /** Wait for any pending incremental checkpoint to finish (useful in tests). */
  waitForCheckpoints(): Promise<void> {
    return this.checkpointQueue;
  }

  private async flushCheckpoint(): Promise<void> {
    // 1. Atomic local checkpoint first so disk always has the latest completed turn
    //    even if Open WebUI is temporarily unreachable.
    this.saveTranscript("in_progress", this.openWebUIChatId, true);
    // 2. Sync to Open WebUI (creates chat on first completed turn, updates in place thereafter).
    const prevId = this.openWebUIChatId;
    const chatId = await this.saveToOpenWebUI();
    if (chatId && chatId !== prevId) {
      this.saveTranscript("in_progress", chatId, true);
    }
  }

  private async saveToOpenWebUI(): Promise<string | null> {
    if (!this.student || !config.openwebui.baseUrl) {
      if (this.stopping) {
        this.log('not saved to Open WebUI: no student sign-in (open from Open WebUI\'s "Talk to the avatar" button)');
      }
      return null;
    }
    if (this.transcript.list().filter((t) => t.text.trim()).length === 0) return null;

    const targetVersion = this.transcriptVersion;
    if (this.activeChatId && targetVersion === this.savedOpenWebUIVersion) {
      return this.activeChatId;
    }

    const models: Record<Speaker, string> = {};
    const names: Record<Speaker, string> = {};
    for (const c of this.scenario.characters) {
      models[c.id] = this.scenario.modelId;
      names[c.id] = c.name;
    }

    const chatIdToUpdate = this.activeChatId ?? this.targetChatId;
    if (chatIdToUpdate) {
      try {
        const tags = this.chatTagged ? [] : ["avatar"];
        const id = await appendToChat(
          this.student.token,
          chatIdToUpdate,
          ({ parentId, parentRole }) =>
            this.transcript.toOpenWebUIMessages({
              models,
              names,
              parentId,
              parentRole,
              avatarSessionId: this.sessionId,
            }),
          tags,
          this.sessionId,
        );
        this.activeChatId = id;
        this.openWebUIChatId = id;
        this.chatTagged = true;
        this.savedOpenWebUIVersion = targetVersion;
        this.log(
          `${this.stopping ? "saved" : "checkpointed"} to Open WebUI chat ${id}${this.student.user ? ` for ${this.student.user.email}` : ""}`,
        );
        return id;
      } catch (err) {
        if (this.activeChatId) {
          this.log(
            `Open WebUI sync to chat ${this.activeChatId} failed (local transcript preserved): ${err instanceof Error ? err.message : err}`,
          );
          return this.activeChatId;
        }
        this.log(
          `Open WebUI append to chat ${chatIdToUpdate} failed (${err instanceof Error ? err.message : err}) — falling back to new chat`,
        );
      }
    }

    const day = this.startedAt.toISOString().slice(0, 16).replace("T", " ");
    const chat = this.transcript.toOpenWebUIChat({
      title: `[Avatar] ${this.scenario.title} — ${day} UTC`,
      models,
      names,
      avatarSessionId: this.sessionId,
    });
    if (!chat) return null;
    try {
      const id = await createChat(this.student.token, chat, ["avatar"]);
      this.activeChatId = id;
      this.openWebUIChatId = id;
      this.chatTagged = true;
      this.savedOpenWebUIVersion = targetVersion;
      this.log(`saved to Open WebUI as chat ${id}${this.student.user ? ` for ${this.student.user.email}` : ""}`);
      return id;
    } catch (err) {
      this.log(`Open WebUI save FAILED (local transcript preserved): ${err instanceof Error ? err.message : err}`);
      return null;
    }
  }

  private saveTranscript(reason: string, openWebUIChatId: string | null = null, quiet = false): void {
    const t = config.transcripts;
    const u = this.student?.user;
    try {
      const file = this.transcript.save(t.dir, {
        sessionId: this.sessionId,
        scenarioTitle: this.scenario.title,
        modelId: this.scenario.modelId,
        speakerIds: this.speakerIds,
        model: config.gptlive.model,
        decisionModel: this.isMulti ? config.couple.decisionModel : "none",
        personaSource: this.scenario.source,
        student: u ? { id: u.id, name: u.name, email: u.email } : { id: t.studentId, name: t.studentName, email: t.studentEmail },
        startedAt: this.startedAt,
        endedAt: new Date(),
        endReason: reason,
        openWebUIChatId,
      });
      if (!quiet) this.log(file ? `transcript saved: ${file}` : "transcript empty — nothing saved");
    } catch (err) {
      this.log(`transcript save failed: ${err instanceof Error ? err.message : err}`);
    }
  }

  tryAttachFrontend(ws: WebSocket): boolean {
    if (this.frontend) return false;
    this.frontend = ws;
    if (this.readyEmitted) this.emit({ type: "ready" });
    return true;
  }

  detachFrontend(ws: WebSocket): void {
    if (this.frontend === ws) this.frontend = null;
  }

  sendMicAudio(audioB64: string): void {
    this.lastActivityAt = Date.now();
    for (const p of Object.values(this.participants)) {
      p.bridge.sendMicAudio(audioB64);
    }
  }

  // ── events from participants ──────────────────────────────────────────────

  onParticipantReady(): void {
    if (this.readyEmitted || !Object.values(this.participants).every((p) => p.ready)) return;
    this.readyEmitted = true;
    this.log(`all ${this.speakerIds.length} participant(s) ready (${this.scenario.source})`);
    this.emit({ type: "ready" });
    const lead = this.speakerIds[0]!;
    this.emit({ type: "floor", speaker: lead, why: "greeting" });
    this.transcript.floorChange(lead, "greeting");
  }

  onParticipantAudio(participant: Participant, audioB64: string): void {
    const who = participant.who;
    const voiced = isVoiced(audioB64);

    // Single-speaker fast path: always forward directly.
    if (!this.isMulti) {
      participant.forward(audioB64, voiced);
      if (voiced) {
        this.clearNudge();
        this.lastSpeaker = who;
        this.spokeThisRound.add(who);
      }
      return;
    }

    if (this.floor === who) {
      participant.forward(audioB64, voiced);
      if (voiced) {
        this.clearNudge();
        this.lastSpeaker = who;
        this.spokeThisRound.add(who);
      }
      return;
    }
    if (this.floor !== null) {
      if (voiced) this.markSuppressed(who);
      return;
    }
    if (!voiced && (this.held[who]?.length ?? 0) === 0) return;
    (this.held[who] ??= []).push(audioB64);
    this.firstHeld ??= who;
    this.holdTimer ??= setTimeout(() => {
      this.holdTimer = null;
      if (this.floor !== null) return;
      const fallback =
        namedSpeaker(this.decidedText, this.scenario.characters) ??
        this.firstHeld ??
        this.speakerIds.find((id) => (this.held[id]?.length ?? 0) > 0) ??
        this.speakerIds[0]!;
      this.setFloor(fallback, "decision too slow — first to answer");
    }, DECISION_WAIT_MS);
  }

  onParticipantTurn(participant: Participant, turn: Turn): void {
    if (turn.role === "user") {
      if (participant.who === this.ear) this.onAdviserTurn(turn);
      return;
    }
    const who = participant.who;
    if (this.isMulti && this.floor !== who && !this.spokeThisRound.has(who)) return;
    const id = `${who}_${turn.id}`;
    this.emit({ type: "turn", ...turn, id, speaker: who });
    this.transcript.record(id, who, turn.text, turn.done);
    if (turn.text.trim()) this.transcriptVersion += 1;
    if (!turn.done || !turn.text.trim()) return;
    this.scheduleCheckpoint();

    const p = participant.profile;
    const said = turn.text.trim().slice(0, 600);
    this.pushHistory(`${p.name}: ${said}`);

    if (!this.isMulti) return;

    // Share what this speaker said as silent context to every other participant.
    for (const otherId of this.speakerIds) {
      if (otherId === who) continue;
      this.participants[otherId]!.bridge.append("thinking", `(${p.name} just said to the adviser: "${said}")`);
    }

    if (this.chimeIn && this.chimedRound !== this.round && this.floor === who) {
      const chimer = this.pickChimeInSpeaker(who);
      if (chimer) {
        this.chimedRound = this.round;
        const chimerProfile = this.participants[chimer]!.profile;
        this.log(`${chimerProfile.name} chimes in after ${p.name}`);
        this.setFloor(chimer, "chime-in");
        this.participants[chimer]!.bridge.append(
          "instructions",
          `${p.name} just answered the adviser. Add one short, natural sentence from your own point of view, then stop and let the adviser continue.`,
        );
        return;
      }
    }

    // Character-to-character handoff.
    if (this.floor === who && this.handoffs < MAX_HANDOFFS) {
      for (const otherId of this.speakerIds) {
        if (otherId === who) continue;
        const otherProfile = this.participants[otherId]!.profile;
        if (handsOffTo(said, otherProfile.name)) {
          this.handoffs += 1;
          this.log(`handoff ${p.name} → ${otherProfile.name} (${this.handoffs}/${MAX_HANDOFFS})`);
          this.setFloor(otherId, "handoff");
          this.participants[otherId]!.bridge.append(
            "instructions",
            `${p.name} just spoke to you directly: "${said}". Answer ${p.name} now, briefly and in your own words, then let the adviser continue.`,
          );
          break;
        }
      }
    }
  }

  /** Backward-compatible alias for tests calling `onSpouseTurn`. */
  onSpouseTurn(participant: Participant, turn: Turn): void {
    this.onParticipantTurn(participant, turn);
  }

  onAdviserStarted(participant: Participant): void {
    if (participant.who !== this.ear) return;
    this.round += 1;
    this.handoffs = 0;
    this.adviserDoneThisRound = false;
    this.clearNudge();
    if (this.decideTimer) clearTimeout(this.decideTimer);
    this.decideTimer = null;
    this.latestAdviserText = "";
    this.adviserNow = "";
    this.decidedText = "";
    this.chimeIn = false;
    this.spokeThisRound.clear();
    this.suppressedThisRound.clear();
    this.dropHeld();

    if (!this.isMulti) {
      this.floor = this.speakerIds[0]!;
      this.floorSource = "single";
      this.watchBargeIn();
      return;
    }

    const s = this.lastSpeaker ? this.participants[this.lastSpeaker] : null;
    const continuing = s?.lastVoicedAt != null && Date.now() - s.lastVoicedAt < CONTINUING_MS;
    this.floor = continuing ? this.lastSpeaker : null;
    this.floorSource = continuing ? "continuing" : "open";
    this.watchBargeIn();
  }

  // ── delegated turns (Open WebUI knowledge) ────────────────────────────────

  async onDelegation(participant: Participant, delegationId: string): Promise<void> {
    const round = this.round;
    const question =
      this.adviserNow ||
      [...this.history].reverse().find((l) => l.startsWith("Adviser"))?.replace(/^Adviser[^:]*:\s*/, "") ||
      "";
    const p = participant.profile;
    const started = Date.now();
    const record = (outcome: "answered" | "stale" | "failed", chunks: Chunk[]) => {
      const ms = Date.now() - started;
      const sources = [...new Set(chunks.map((c) => c.source))];
      this.transcript.retrieval({ speaker: participant.who, question, sources, ms, outcome });
      this.log(
        `${p.name}: delegated turn ${outcome} in ${ms}ms (${chunks.length} chunks${sources.length ? `: ${sources.join(", ")}` : ""}) for "${question.slice(0, 60)}"`,
      );
    };

    if (this.isMulti && this.floor !== null && this.floor !== participant.who) {
      const holderName = this.participants[this.floor]?.profile.name ?? "another client";
      participant.bridge.append("thinking", `(${holderName} is answering this one.)`, delegationId);
      record("stale", []);
      return;
    }

    let chunks: Chunk[] = [];
    try {
      chunks = await this.search(p.knowledge, question);
      if (round !== this.round || this.stopping) {
        participant.bridge.append(
          "thinking",
          "(The adviser moved on; that earlier question no longer needs an answer.)",
          delegationId,
        );
        record("stale", chunks);
        return;
      }
      const commentary = formatRetrievedCommentary(p, chunks);
      participant.bridge.append("commentary", commentary, delegationId);
      record("answered", chunks);
    } catch (err) {
      this.log(`${p.name}: delegated turn failed: ${err instanceof Error ? err.message : err}`);
      participant.bridge.append(
        "commentary",
        `${p.name} can't remember that detail right now and says so briefly, offering to look it up at home.`,
        delegationId,
      );
      record("failed", chunks);
    }
  }

  private search(knowledge: SpouseKnowledge, question: string): Promise<Chunk[]> {
    const key = `${knowledge.collections.join(",")}|${question}`;
    let hit = this.searches.get(key);
    if (!hit) {
      hit = queryKnowledge(knowledge.collections, question, config.openwebui.retrievalTimeoutMs)
        .catch((err: unknown) => {
          this.log(`Open WebUI retrieval error (${err instanceof Error ? err.message : err}) — using local-kb fallback`);
          return [] as Chunk[];
        })
        .then((chunks) => {
          if (chunks.length >= 2) return chunks;
          const local = searchLocalKnowledge(knowledge.rawFiles, question);
          if (local.length > 0) {
            this.log(
              `Open WebUI retrieval returned ${chunks.length} chunk(s) — supplemented with ${local.length} local-kb chunks`,
            );
          }
          const seen = new Set(chunks.map((c) => c.text.slice(0, 120)));
          const merged = [...chunks];
          for (const c of local) {
            if (merged.length >= config.openwebui.retrievalTopK) break;
            if (!seen.has(c.text.slice(0, 120))) {
              seen.add(c.text.slice(0, 120));
              merged.push(c);
            }
          }
          return merged;
        });
      this.searches.set(key, hit);
      hit.catch(() => this.searches.delete(key));
    }
    return hit;
  }

  // ── floor ─────────────────────────────────────────────────────────────────

  private onAdviserTurn(turn: Turn): void {
    const id = `adv_${turn.id}`;
    if (turn.text.trim()) this.adviserNow = turn.text.trim();
    this.emit({ type: "turn", ...turn, id });
    this.transcript.record(id, "adviser", turn.text, turn.done);
    if (turn.text.trim()) this.transcriptVersion += 1;
    if (turn.done && turn.text.trim()) this.scheduleCheckpoint();

    if (!this.isMulti) {
      if (turn.done && turn.text.trim()) {
        this.pushHistory(`Adviser: ${turn.text.trim()}`);
        this.adviserDoneThisRound = true;
        this.scheduleNudge();
      }
      return;
    }

    const talking = this.lastSpeaker ? this.participants[this.lastSpeaker] : null;
    const stillTalking =
      talking?.lastVoicedAt != null && Date.now() - talking.lastVoicedAt < BACKCHANNEL_WINDOW_MS;
    if (
      turn.done &&
      stillTalking &&
      this.lastSpeaker &&
      isBackchannel(turn.text) &&
      !namedSpeaker(turn.text, this.scenario.characters)
    ) {
      const talkingName = this.participants[this.lastSpeaker]!.profile.name;
      this.pushHistory(`Adviser (while ${talkingName} was talking): ${turn.text.trim()}`);
      if (this.floor !== this.lastSpeaker) this.setFloor(this.lastSpeaker, "backchannel");
      return;
    }
    if (turn.done && turn.text.trim()) {
      this.pushHistory(`Adviser: ${turn.text.trim()}`);
      this.adviserDoneThisRound = true;
    }

    const named = namedSpeaker(turn.text, this.scenario.characters);
    if (named) {
      const current = this.floor;
      const answering = current !== null && current !== named && this.spokeThisRound.has(current);
      if (!answering && (current !== named || this.floorSource !== "named")) this.setFloor(named, "named");
      if (turn.done) this.scheduleNudge();
      return;
    }
    if (this.floorSource === "named") {
      if (turn.done) this.scheduleNudge();
      return;
    }
    this.latestAdviserText = turn.text.trim();
    const round = this.round;
    if (turn.done) {
      if (this.decideTimer) clearTimeout(this.decideTimer);
      this.decideTimer = null;
      void this.decide(round, this.latestAdviserText);
      return;
    }
    if (this.latestAdviserText.split(/\s+/).length < DECISION_MIN_WORDS || this.decideTimer) return;
    const wait = Math.max(0, this.lastDecisionAt + DECISION_THROTTLE_MS - Date.now());
    this.decideTimer = setTimeout(() => {
      this.decideTimer = null;
      if (round === this.round) void this.decide(round, this.latestAdviserText);
    }, wait);
  }

  private async decide(round: number, text: string): Promise<void> {
    if (!text || text === this.decidedText || this.stopping) return;
    this.decidedText = text;
    const seq = ++this.decisionSeq;
    const started = Date.now();
    this.lastDecisionAt = started;
    let result: SpeakerDecision | null = null;
    try {
      result = await decideSpeaker(this.scenario, this.history.slice(-HISTORY_LINES), text, this.lastSpeaker);
    } catch (err) {
      this.log(`decision failed: ${err instanceof Error ? err.message : err}`);
    }
    const ms = Date.now() - started;
    if (!result) {
      this.log(`decision returned nothing usable (${ms}ms)`);
      return;
    }
    if (round !== this.round || this.stopping) return;
    if (seq !== this.decisionSeq && this.floor !== null) return;
    const odds = formatProbabilities(result.probabilities, this.speakerIds);
    this.log(
      `decision: ${result.speaker}${result.chimeIn ? " +chime-in" : ""} in ${ms}ms` +
        `${odds ? ` (${odds})` : ""} for "${text.slice(0, 60)}"`,
    );
    if (this.floorSource === "named") return;
    this.chimeIn = result.chimeIn;
    this.lastDecisionProbs = result.probabilities;
    if (this.floor && this.floor !== result.speaker && this.spokeThisRound.has(this.floor)) {
      this.log(`decision ignored: ${this.participants[this.floor]!.profile.name} is already answering`);
      return;
    }
    this.setFloor(
      result.speaker,
      `${config.couple.decisionModel} in ${Date.now() - started}ms` +
        `${odds ? ` [${odds}]` : ""}${result.chimeIn ? " (+chime-in)" : ""}`,
    );
  }

  private pickChimeInSpeaker(current: Speaker): Speaker | null {
    const others = this.speakerIds.filter((id) => id !== current);
    if (others.length === 0) return null;
    if (others.length === 1) return others[0]!;
    // For 3+ characters, pick the runner-up by decision probability.
    return [...others].sort((a, b) => (this.lastDecisionProbs[b] ?? 0) - (this.lastDecisionProbs[a] ?? 0))[0]!;
  }

  private setFloor(who: Speaker, why: string): void {
    if (this.holdTimer) {
      clearTimeout(this.holdTimer);
      this.holdTimer = null;
    }
    const changed = this.floor !== who;
    this.floor = who;
    this.floorSource = why === "named" ? "named" : why;
    this.emit({ type: "floor", speaker: who, why });
    this.transcript.floorChange(who, why);
    if (changed) {
      this.log(`floor → ${this.participants[who]!.profile.name} (${why})`);
      for (const otherId of this.speakerIds) {
        if (otherId === who) continue;
        const o = this.participants[otherId]!;
        if (o.lastVoicedAt !== null && Date.now() - o.lastVoicedAt < YIELD_STALE_MS) o.media.interrupt();
      }
    }
    const winner = this.participants[who]!;
    const winnerHeld = this.held[who] ?? [];
    for (const chunk of winnerHeld) winner.forward(chunk);
    if (winnerHeld.length) {
      this.clearNudge();
      this.lastSpeaker = who;
      this.spokeThisRound.add(who);
    } else if (this.adviserDoneThisRound) {
      this.scheduleNudge();
    }
    for (const otherId of this.speakerIds) {
      if (otherId === who) continue;
      if ((this.held[otherId]?.length ?? 0) > 0) this.markSuppressed(otherId);
    }
    this.resetHeld();
  }

  private resetHeld(): void {
    for (const id of this.speakerIds) this.held[id] = [];
    this.firstHeld = null;
  }

  private dropHeld(): void {
    if (this.holdTimer) {
      clearTimeout(this.holdTimer);
      this.holdTimer = null;
    }
    this.resetHeld();
  }

  private markSuppressed(who: Speaker): void {
    if (this.suppressedThisRound.has(who)) return;
    this.suppressedThisRound.add(who);
    const holderName = this.floor ? (this.participants[this.floor]?.profile.name ?? "another client") : "another client";
    this.participants[who]!.bridge.append(
      "thinking",
      `(${holderName} is answering the adviser this time, not you. Your own reply was not heard by anyone, so do not continue or repeat it. Listen to ${holderName}.)`,
    );
  }

  private clearNudge(): void {
    if (this.nudgeTimer) {
      clearTimeout(this.nudgeTimer);
      this.nudgeTimer = null;
    }
  }

  /**
   * If the floor holder stays silent after the adviser finishes speaking,
   * nudge them once so the meeting never stalls.
   */
  private scheduleNudge(): void {
    this.clearNudge();
    const round = this.round;
    const who = this.floor;
    if (!who || this.stopping || this.nudgedRound === round || this.spokeThisRound.has(who)) return;
    this.nudgeTimer = setTimeout(() => {
      this.nudgeTimer = null;
      if (this.stopping || round !== this.round || this.floor !== who || this.spokeThisRound.has(who)) return;
      this.nudgedRound = round;
      const p = this.participants[who]!;
      const said = this.adviserNow.slice(0, 300);
      this.log(`silence recovery — nudging ${p.profile.name} to respond`);
      p.bridge.append(
        "instructions",
        `It is your turn to answer the adviser right now. The adviser just said: "${said || "(spoke to you)"}". Reply aloud now in 1 to 3 short, natural spoken sentences in character.`,
      );
    }, SILENCE_NUDGE_MS);
    this.nudgeTimer.unref();
  }

  // ── barge-in ──────────────────────────────────────────────────────────────

  private watchBargeIn(): void {
    if (this.interruptWatch) return;
    this.interruptWatch = setTimeout(() => {
      this.interruptWatch = null;
      const who = this.lastSpeaker;
      if (!who || this.stopping) return;
      const s = this.participants[who]!;
      if (s.lastVoicedAt === null) return;
      if (this.lastInterruptAt !== null && Date.now() - this.lastInterruptAt < INTERRUPT_COOLDOWN_MS) return;
      const quietFor = Date.now() - s.lastVoicedAt;
      if (quietFor < YIELD_QUIET_MS || quietFor > YIELD_STALE_MS) return;
      this.lastInterruptAt = Date.now();
      this.log(`adviser barge-in — clearing ${s.profile.name}'s audio`);
      s.media.interrupt();
      this.emit({ type: "interrupted", speaker: who });
      this.transcript.markInterrupted(who);
      this.transcriptVersion += 1;
      s.bridge.append(
        "thinking",
        "(The adviser cut you off before you finished that reply; they did not hear the rest. Do not repeat it unless they ask.)",
      );
    }, YIELD_GRACE_MS);
  }

  // ── plumbing ──────────────────────────────────────────────────────────────

  private pushHistory(line: string): void {
    this.history.push(line);
    if (this.history.length > HISTORY_LINES * 2) this.history.splice(0, this.history.length - HISTORY_LINES * 2);
  }

  private async runLeg(name: string, run: () => Promise<void>): Promise<void> {
    try {
      await run();
    } catch (err) {
      if (!this.stopping) this.log(`${name} leg failed: ${err instanceof Error ? err.message : err}`);
    }
    if (this.stopping) return;
    this.log(`${name} leg exited — ending meeting`);
    this.emit({ type: "error", message: `the ${name} connection dropped — saving your transcript` });
    this.onDead(this.sessionId, "leg_died");
  }

  emit(message: ServerMessage): void {
    const ws = this.frontend;
    if (!ws || ws.readyState !== ws.OPEN) return;
    try {
      ws.send(JSON.stringify(message));
    } catch {
      this.frontend = null;
    }
  }

  log(msg: string): void {
    console.log(`[meeting ${this.sessionId.slice(0, 8)}] ${msg}`);
  }
}

export { CoupleSession as AvatarSession };
