/**
 * The wire protocol between the web client and the orchestrator.
 *
 * This file IS the contract. The server imports it to type what it emits, the
 * client imports it to type its message switch.
 *
 * Deliberately absent: avatar audio and video. Those reach the browser over
 * LiveKit (the server threads GPT-Live's audio into each avatar directly), so
 * this socket only carries what LiveKit cannot — mic audio up, transcripts,
 * floor state, warnings, and errors down.
 */

/** Dynamic speaker identifier (e.g. "tony", "antonella", "client", "elena"). */
export type Speaker = string;

/** Metadata for one avatar participant sent to the browser on session start. */
export interface SpeakerInfo {
  id: Speaker;
  name: string;
  role: string;
  /** CSS color accent for the tile and transcript label. */
  color?: string;
}

/**
 * One conversational turn, projected from GPT-Live's transcript fragments.
 * Streaming updates re-send the same `id` with longer `text`; the client
 * rewrites that line in place and only breaks to a new line on a new id.
 */
export interface Turn {
  id: string;
  role: "user" | "assistant";
  text: string;
  done: boolean;
  /** Which avatar character said an assistant turn. */
  speaker?: Speaker;
}

/** Server → browser. */
export type ServerMessage =
  | { type: "ready" }
  | ({ type: "turn" } & Turn)
  /**
   * The avatar was cut off mid-sentence; what it was saying is never coming.
   */
  | { type: "interrupted"; speaker?: Speaker }
  /**
   * Multi-speaker meetings: who has the floor (answers the adviser) now, and why —
   * "named", the decision model and its time, "chime-in", "handoff",
   * "backchannel", "greeting", etc.
   */
  | { type: "floor"; speaker: Speaker; why?: string }
  /** Non-fatal notice (e.g. approaching max session time). */
  | { type: "warning"; message: string }
  | { type: "error"; message: string };

/** Browser → server. */
export type ClientMessage =
  /** Base64 PCM16 mono @ 24kHz, produced by the AudioWorklet in micCapture.ts. */
  | { type: "mic_audio"; audio: string }
  | { type: "stop" };
