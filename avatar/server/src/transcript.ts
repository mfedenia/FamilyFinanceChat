/**
 * Meeting transcripts, saved automatically when a meeting ends.
 *
 * Every turn shown on screen is recorded as it streams: the adviser's (the
 * student's) words, and each character's words that were actually heard. When
 * the meeting ends — End, closing the tab, the idle watchdog, max-duration cap,
 * or shutdown — one JSON file is atomically written to TRANSCRIPTS_DIR:
 *
 *   { session_id, scenario_title, model_id, mode, student, persona_source,
 *     started_at, ended_at, end_reason, metrics, turns, floor, retrievals,
 *     openwebui_chat_id }
 *
 * Only text is kept; audio is never stored.
 */

import { randomUUID } from "node:crypto";
import { mkdirSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Speaker } from "../../shared/messages";

export type TranscriptSpeaker = "adviser" | Speaker;

export interface RecordedTurn {
  id: string;
  speaker: TranscriptSpeaker;
  /** Adviser turns only: the character who answered it (filled in at save). */
  answered_by?: Speaker;
  text: string;
  started_at: string;
  ended_at: string;
  /** A character was cut off: words after the cut may not have been heard. */
  interrupted: boolean;
  /** False when the meeting ended before the turn finished. */
  complete: boolean;
}

export interface FloorEvent {
  at: string;
  speaker: Speaker;
  why: string;
}

/** One delegated turn: what was asked, what Open WebUI's knowledge returned, how long it took. */
export interface RetrievalEvent {
  at: string;
  speaker: Speaker;
  question: string;
  sources: string[];
  ms: number;
  outcome: "answered" | "stale" | "failed";
}

export interface MeetingMeta {
  sessionId: string;
  scenarioTitle?: string;
  modelId?: string;
  speakerIds?: Speaker[];
  model: string;
  decisionModel: string;
  personaSource: string;
  student: { id: string; name: string; email: string };
  startedAt: Date;
  endedAt: Date;
  endReason: string;
  /** Set when the meeting was also saved as an Open WebUI chat. */
  openWebUIChatId?: string | null;
}

export interface OpenWebUIMessage {
  id: string;
  parentId: string | null;
  childrenIds: string[];
  role: "user" | "assistant";
  content: string;
  timestamp: number;
  model?: string;
  modelName?: string;
  modelIdx?: number;
  models?: string[];
  done?: boolean;
  metadata?: Record<string, unknown>;
}

export interface SpeakerMetrics {
  turns: number;
  words: number;
  answered_adviser: number;
  interrupted: number;
}

const words = (s: string) => s.split(/\s+/).filter(Boolean).length;

export class TranscriptRecorder {
  private readonly turns = new Map<string, RecordedTurn>();
  private readonly floor: FloorEvent[] = [];
  private interruptions = 0;
  private readonly retrievals: RetrievalEvent[] = [];

  /** Every streaming update and the final one of each turn. */
  record(id: string, speaker: TranscriptSpeaker, text: string, done: boolean): void {
    const now = new Date().toISOString();
    const clean = text.trim();
    const existing = this.turns.get(id);
    if (existing) {
      if (clean) existing.text = clean;
      existing.ended_at = now;
      existing.complete ||= done;
      return;
    }
    if (!clean) return;
    this.turns.set(id, {
      id,
      speaker,
      text: clean,
      started_at: now,
      ended_at: now,
      interrupted: false,
      complete: done,
    });
  }

  /** The adviser cut this character off: mark their latest turn. */
  markInterrupted(who: Speaker): void {
    this.interruptions += 1;
    const last = this.list().reverse().find((t) => t.speaker === who);
    if (last) last.interrupted = true;
  }

  floorChange(speaker: Speaker, why: string): void {
    this.floor.push({ at: new Date().toISOString(), speaker, why });
  }

  list(): RecordedTurn[] {
    return [...this.turns.values()].sort((a, b) => a.started_at.localeCompare(b.started_at));
  }

  /** Turns with each adviser turn linked to the character who spoke next. */
  private linked(): RecordedTurn[] {
    const turns = this.list().map((t) => ({ ...t }));
    for (let i = 0; i < turns.length; i++) {
      const t = turns[i]!;
      if (t.speaker !== "adviser") continue;
      const reply = turns.slice(i + 1).find((n) => n.speaker !== "adviser");
      if (reply && reply.speaker !== "adviser") t.answered_by = reply.speaker;
    }
    return turns;
  }

  metrics(knownSpeakers: Speaker[] = []) {
    const turns = this.linked();
    const of = (s: TranscriptSpeaker) => turns.filter((t) => t.speaker === s);
    const wordsOf = (list: RecordedTurn[]) => list.reduce((n, t) => n + words(t.text), 0);

    const speakerSet = new Set<Speaker>(knownSpeakers);
    for (const t of turns) {
      if (t.speaker !== "adviser") speakerSet.add(t.speaker);
    }

    const adviserWords = wordsOf(of("adviser"));
    const speakers: Record<Speaker, SpeakerMetrics> = {};
    let clientWords = 0;
    for (const s of speakerSet) {
      const sTurns = of(s);
      const sWords = wordsOf(sTurns);
      clientWords += sWords;
      speakers[s] = {
        turns: sTurns.length,
        words: sWords,
        answered_adviser: of("adviser").filter((t) => t.answered_by === s).length,
        interrupted: sTurns.filter((t) => t.interrupted).length,
      };
    }

    return {
      adviser_turns: of("adviser").length,
      adviser_words: adviserWords,
      client_words: clientWords,
      adviser_word_share:
        adviserWords + clientWords ? +(adviserWords / (adviserWords + clientWords)).toFixed(3) : null,
      interruptions_by_adviser: this.interruptions,
      speakers,
      // Spread per-speaker stats at top level too for backward compatibility
      // with scripts reading `metrics.tony` / `metrics.antonella`.
      ...speakers,
    };
  }

  /** A delegated turn answered from Open WebUI's knowledge (kept for checking afterwards). */
  retrieval(entry: Omit<RetrievalEvent, "at">): void {
    this.retrievals.push({ at: new Date().toISOString(), ...entry });
  }

  /**
   * Build chained Open WebUI messages (both for a new chat and for appending to
   * an existing chat). The student is `user`; the client character(s) are
   * `assistant`, each line prefixed with who spoke. Back-to-back turns of the
   * same role are merged into one message so Open WebUI and the grading
   * extractor keep clean `user -> assistant` alternation.
   *
   * When the meeting opens with an assistant turn (lead character's greeting)
   * and either there is no parent message or the parent message is already
   * `assistant`, a brief `user` marker turn is inserted first so the tree never
   * starts with an orphan `assistant` root or chains two `assistant` turns
   * back-to-back.
   */
  toOpenWebUIMessages(opts: {
    models: Record<Speaker, string>;
    names: Record<Speaker, string>;
    parentId?: string | null;
    parentRole?: string | null;
    avatarSessionId?: string;
  }): OpenWebUIMessage[] {
    const turns = this.list().filter((t) => t.text.trim());
    if (turns.length === 0) return [];
    const models = [...new Set(Object.values(opts.models))];
    const metadata = opts.avatarSessionId ? { avatarSessionId: opts.avatarSessionId } : undefined;
    const merged: OpenWebUIMessage[] = [];

    const firstRole = turns[0]!.speaker === "adviser" ? "user" : "assistant";
    if (firstRole === "assistant" && (!opts.parentId || opts.parentRole === "assistant")) {
      merged.push({
        id: randomUUID(),
        parentId: opts.parentId ?? null,
        childrenIds: [],
        role: "user",
        content: "[Started avatar meeting]",
        timestamp: Math.floor(Date.parse(turns[0]!.started_at) / 1000),
        models,
        ...(metadata ? { metadata } : {}),
      });
    }

    for (const t of turns) {
      const role = t.speaker === "adviser" ? "user" : "assistant";
      const displayName = t.speaker === "adviser" ? "Adviser" : (opts.names[t.speaker] ?? t.speaker);
      const line =
        t.speaker === "adviser"
          ? t.text
          : `${displayName}: ${t.text}${t.interrupted ? " [interrupted]" : ""}`;
      const last = merged.at(-1);
      if (last && last.role === role) {
        last.content += `\n\n${line}`;
        continue;
      }
      const msg: OpenWebUIMessage = {
        id: randomUUID(),
        parentId: last?.id ?? opts.parentId ?? null,
        childrenIds: [],
        role,
        content: line,
        timestamp: Math.floor(Date.parse(t.started_at) / 1000),
        ...(metadata ? { metadata } : {}),
      };
      if (role === "assistant") {
        const who = t.speaker as Speaker;
        Object.assign(msg, {
          model: opts.models[who] ?? models[0] ?? "",
          modelName: displayName,
          modelIdx: 0,
          done: true,
        });
      } else {
        msg.models = models;
      }
      if (last) last.childrenIds.push(msg.id);
      merged.push(msg);
    }
    return merged;
  }

  /**
   * The meeting as an Open WebUI chat document (POST /api/v1/chats/new), in
   * the shape Open WebUI's own UI saves: a `history` tree for the sidebar
   * view and a flat `messages` list, which is what the grading extraction
   * (grading_feature/backend/extract_chats.py) reads.
   * Returns null when nothing was said.
   */
  toOpenWebUIChat(opts: {
    title: string;
    models: Record<Speaker, string>;
    names: Record<Speaker, string>;
    avatarSessionId?: string;
  }): Record<string, unknown> | null {
    const merged = this.toOpenWebUIMessages(opts);
    if (merged.length === 0) return null;
    const models = [...new Set(Object.values(opts.models))];
    return {
      title: opts.title,
      models,
      params: {},
      history: {
        messages: Object.fromEntries(merged.map((m) => [m.id, m])),
        currentId: merged.at(-1)!.id,
      },
      messages: merged,
      tags: [],
      timestamp: merged[0]!.timestamp * 1000,
    };
  }

  /** Write the meeting file atomically; returns its path, or null when nothing was said. */
  save(dir: string, meta: MeetingMeta): string | null {
    if (this.turns.size === 0) return null;
    mkdirSync(dir, { recursive: true });
    const speakerIds = meta.speakerIds ?? [];
    const record = {
      session_id: meta.sessionId,
      scenario_title: meta.scenarioTitle ?? null,
      model_id: meta.modelId ?? null,
      mode: speakerIds.length === 1 ? "single-avatar-voice" : "multi-avatar-voice",
      model: meta.model,
      decision_model: meta.decisionModel,
      persona_source: meta.personaSource,
      student: meta.student,
      started_at: meta.startedAt.toISOString(),
      ended_at: meta.endedAt.toISOString(),
      end_reason: meta.endReason,
      metrics: this.metrics(speakerIds),
      turns: this.linked(),
      floor: this.floor,
      retrievals: this.retrievals,
      openwebui_chat_id: meta.openWebUIChatId ?? null,
    };
    const stamp = meta.startedAt.toISOString().replace(/[:.]/g, "-");
    const file = join(dir, `${stamp}_meeting_${meta.sessionId.slice(0, 8)}.json`);
    const tmp = `${file}.tmp`;
    writeFileSync(tmp, JSON.stringify(record, null, 2), "utf8");
    renameSync(tmp, file);
    return file;
  }
}
