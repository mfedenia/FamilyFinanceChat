/**
 * Dynamic N-character avatar meeting page (1 to 4 avatars, 1 mic, 1 session
 * websocket). Renders tiles, speaker names, colors, and routing indicators
 * directly from the server's `/api/couple/start` response for any Open WebUI
 * scenario model.
 */
import type { Speaker, Turn } from "../../shared/messages";
import { joinAvatarRoom, type AvatarRoom } from "./livekitRoom";
import { startMicCapture, type MicCapture } from "./micCapture";
import { openSessionSocket, type SessionSocket } from "./socket";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const titleEl = $<HTMLHeadingElement>("title");
const subtitleEl = $<HTMLParagraphElement>("subtitle");
const warningEl = $<HTMLDivElement>("warning");
const stageEl = $<HTMLDivElement>("stage");
const hintEl = $<HTMLParagraphElement>("hint");
const startBtn = $<HTMLButtonElement>("start");
const stopBtn = $<HTMLButtonElement>("stop");
const micBtn = $<HTMLButtonElement>("mic");
const statusEl = $<HTMLSpanElement>("status");
const transcriptEl = $<HTMLDivElement>("transcript");
const decisionEl = $<HTMLDivElement>("decision");

interface AvatarDescriptor {
  id: Speaker;
  name: string;
  full_name?: string;
  role: string;
  color?: string;
  livekit_url: string;
  livekit_client_token: string;
}

interface TileRefs {
  tile: HTMLDivElement;
  video: HTMLVideoElement;
  audio: HTMLAudioElement;
}

interface StartResponse {
  session_id: string;
  stop_token: string;
  ws_path: string;
  model_id: string;
  scenario_title: string;
  characters: AvatarDescriptor[];
  error?: string;
}

// ── Open WebUI hand-over ────────────────────────────────────────────────────
const TOKEN_KEY = "ffc.owui_token";
const CHAT_ID_KEY = "ffc.owui_chat_id";
const params = new URLSearchParams(location.search);
const requestedModel = params.get("model") ?? "";
const requestedFamily = params.get("family") ?? "";
{
  const fromQuery = params.get("chat_id");
  if (fromQuery) sessionStorage.setItem(CHAT_ID_KEY, fromQuery);
  const fromHash = new URLSearchParams(location.hash.slice(1)).get("owui_token");
  if (fromHash) {
    sessionStorage.setItem(TOKEN_KEY, fromHash);
    history.replaceState(null, "", location.pathname + location.search);
  }
}
const openWebUIToken = (): string => sessionStorage.getItem(TOKEN_KEY) ?? "";
const openWebUIChatId = (): string => params.get("chat_id") ?? sessionStorage.getItem(CHAT_ID_KEY) ?? "";

const apiUrl = (rel: string) => new URL(rel.replace(/^\/+/, ""), location.href).href;

type StatusKind = "idle" | "busy" | "live" | "error";
function setStatus(msg: string, kind: StatusKind = "idle"): void {
  statusEl.textContent = msg;
  statusEl.dataset.kind = kind;
}

function showWarning(msg: string | null): void {
  if (!msg) {
    warningEl.textContent = "";
    delete warningEl.dataset.visible;
    return;
  }
  warningEl.textContent = msg;
  warningEl.dataset.visible = "true";
}

// ── dynamic cast & stage ────────────────────────────────────────────────────

const DEFAULT_COLORS = ["#6ea8ff", "#e7a3d4", "#6ee7b7", "#fbbf24"];
let activeCharacters: AvatarDescriptor[] = [];
const characterMap = new Map<Speaker, AvatarDescriptor>();
const tiles = new Map<Speaker, TileRefs>();
const meters = new Map<
  Speaker,
  { ctx: AudioContext; analyser: AnalyserNode; buf: Uint8Array<ArrayBuffer>; quietSince: number; stream: MediaStream }
>();
let raf = 0;

function renderStage(title: string, characters: AvatarDescriptor[]): void {
  activeCharacters = characters;
  characterMap.clear();
  tiles.clear();

  document.title = title;
  titleEl.textContent = title;
  const names = characters.map((c) => c.name);
  subtitleEl.textContent =
    names.length === 1
      ? `You are the adviser. ${names[0]} is your AI practice client.`
      : `You are the adviser. ${names.join(" and ")} are AI practice clients.`;

  if (characters.length > 1) {
    hintEl.innerHTML =
      `${escapeHtml(characters[0]!.name)} opens the meeting. Speak naturally; say a name ` +
      `(<b>"${escapeHtml(characters[1]!.name)}, …"</b>) to address someone directly. Use headphones so the clients don't hear themselves.`;
  } else if (characters.length === 1) {
    hintEl.textContent = `${characters[0]!.name} opens the meeting. Speak naturally, and use headphones so the client doesn't hear themselves.`;
  }

  stageEl.dataset.count = String(characters.length);
  stageEl.replaceChildren();

  characters.forEach((c, idx) => {
    const color = c.color || DEFAULT_COLORS[idx % DEFAULT_COLORS.length]!;
    const entry = { ...c, color };
    characterMap.set(c.id, entry);

    const tile = document.createElement("div");
    tile.className = "tile";
    tile.style.setProperty("--who", color);

    const video = document.createElement("video");
    video.autoplay = true;
    video.playsInline = true;

    const audio = document.createElement("audio");
    audio.autoplay = true;

    const placeholder = document.createElement("div");
    placeholder.className = "placeholder";
    placeholder.textContent = c.full_name || c.name;

    const floorBadge = document.createElement("div");
    floorBadge.className = "floor";
    floorBadge.textContent = "Answering";

    const label = document.createElement("div");
    label.className = "label";
    const dot = document.createElement("span");
    dot.className = "dot";
    label.append(dot, document.createTextNode(c.name));
    if (c.role && c.role.toLowerCase() !== "client") {
      const small = document.createElement("small");
      small.textContent = c.role;
      label.append(small);
    }

    tile.append(video, audio, placeholder, floorBadge, label);
    stageEl.append(tile);
    tiles.set(c.id, { tile, video, audio });

    audio.addEventListener("playing", () => {
      const stream = audio.srcObject;
      if (!(stream instanceof MediaStream) || meters.get(c.id)?.stream === stream) return;
      void meters.get(c.id)?.ctx.close();
      const ctx = new AudioContext();
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      ctx.createMediaStreamSource(stream).connect(analyser);
      meters.set(c.id, { ctx, analyser, buf: new Uint8Array(analyser.fftSize), quietSince: 0, stream });
    });
    video.addEventListener("playing", () => {
      tile.dataset.live = "";
    });
  });
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]!);
}

// ── transcript ──────────────────────────────────────────────────────────────

const lines = new Map<string, HTMLSpanElement>();
let lastClientLine: HTMLDivElement | null = null;
const lastLineOf = new Map<Speaker, HTMLDivElement>();

function upsertTurn(turn: Turn): void {
  let text = lines.get(turn.id);
  if (!text) {
    const line = document.createElement("div");
    const who = turn.role === "user" ? "you" : (turn.speaker ?? activeCharacters[0]?.id ?? "client");
    line.className = `turn ${who}`;
    const label = document.createElement("span");
    label.className = "who";
    if (who === "you") {
      label.textContent = "You";
    } else {
      const ch = characterMap.get(who);
      label.textContent = ch?.name ?? who;
      if (ch?.color) label.style.color = ch.color;
    }
    text = document.createElement("span");
    text.className = "text";
    line.append(label, text);
    transcriptEl.appendChild(line);
    lines.set(turn.id, text);
    if (turn.role === "assistant") {
      lastClientLine = line;
      if (turn.speaker) lastLineOf.set(turn.speaker, line);
    }
  }
  text.textContent = turn.text;
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

// ── floor + speaking indicators ─────────────────────────────────────────────

function describeWhy(why: string | undefined): string {
  if (!why) return "";
  if (why === "named") return "addressed by name";
  if (why === "greeting") return "opens the meeting";
  if (why === "chime-in") return "adds a view (chime-in)";
  if (why === "handoff") return "invited by another client";
  if (why === "backchannel") return "keeps talking";
  if (why === "continuing") return "was still talking";
  if (why.startsWith("decision too slow")) return "answered first";
  const m = /^(\S+) in (\d+)ms/.exec(why);
  if (m) {
    const odds = /\[([^\]]+)\]/.exec(why)?.[1];
    return `${m[1]}, ${m[2]} ms${odds ? ` · ${odds}` : ""}${why.includes("chime-in") ? " · another may chime in" : ""}`;
  }
  return why;
}

function showFloor(speaker: Speaker | null, why?: string): void {
  for (const [id, ref] of tiles.entries()) {
    if (id === speaker && activeCharacters.length > 1) ref.tile.dataset.floor = "";
    else delete ref.tile.dataset.floor;
  }
  if (!speaker || activeCharacters.length <= 1) {
    decisionEl.textContent = "";
    return;
  }
  const name = characterMap.get(speaker)?.name ?? speaker;
  const reason = describeWhy(why);
  const who = document.createElement("b");
  who.textContent = `→ ${name}`;
  decisionEl.replaceChildren(who, reason ? ` · ${reason}` : "");
}

function tick(now: number): void {
  for (const [id, m] of meters.entries()) {
    const ref = tiles.get(id);
    if (!ref) continue;
    m.analyser.getByteTimeDomainData(m.buf);
    let sum = 0;
    for (let i = 0; i < m.buf.length; i++) {
      const v = ((m.buf[i] ?? 128) - 128) / 128;
      sum += v * v;
    }
    if (Math.sqrt(sum / m.buf.length) > 0.03) {
      m.quietSince = 0;
      ref.tile.dataset.speaking = "";
    } else {
      m.quietSince ||= now;
      if (now - m.quietSince > 500) delete ref.tile.dataset.speaking;
    }
  }
  raf = requestAnimationFrame(tick);
}

// ── session lifecycle ───────────────────────────────────────────────────────

let sessionId: string | null = null;
let stopToken: string | null = null;
let socket: SessionSocket | null = null;
let rooms: AvatarRoom[] = [];
let mic: MicCapture | null = null;
let micMuted = false;
let generation = 0;
let stopping = false;

async function start(): Promise<void> {
  const myGeneration = ++generation;
  const superseded = () => generation !== myGeneration;
  startBtn.disabled = true;
  stopBtn.disabled = false;
  showWarning(null);
  setStatus("loading scenario & starting avatar(s)…", "busy");
  raf ||= requestAnimationFrame(tick);

  let started: StartResponse;
  try {
    const response = await fetch(apiUrl("api/couple/start"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: requestedModel || undefined,
        family: requestedFamily || undefined,
        chat_id: openWebUIChatId() || undefined,
        openwebui_token: openWebUIToken(),
      }),
    });
    started = (await response.json()) as StartResponse;
    if (!response.ok) throw new Error(started.error ?? "could not start the meeting");
  } catch (err) {
    setStatus(err instanceof Error ? err.message : "could not start the meeting", "error");
    startBtn.disabled = false;
    stopBtn.disabled = true;
    return;
  }
  if (superseded()) {
    void endOnServer(started.session_id, started.stop_token);
    return;
  }
  sessionId = started.session_id;
  stopToken = started.stop_token;

  renderStage(started.scenario_title || "Client Meeting", started.characters);
  const castNames = started.characters.map((c) => c.name).join(" and ");
  setStatus(`connecting to ${castNames}…`, "busy");

  try {
    rooms = await Promise.all(
      started.characters.map((c) => {
        const ref = tiles.get(c.id)!;
        return joinAvatarRoom(c.livekit_url, c.livekit_client_token, {
          video: ref.video,
          audio: ref.audio,
        });
      }),
    );
  } catch (err) {
    await stop(err instanceof Error ? err.message : "could not reach the avatar(s)", "error");
    return;
  }
  if (superseded()) return;

  const leadName = started.characters[0]?.name ?? "The client";
  socket = openSessionSocket(started.ws_path, {
    onReady: () => {
      if (superseded()) return;
      setStatus(`live — ${leadName} will say hello, then just talk`, "live");
      void startMicCapture((b64) => socket?.sendMicAudio(b64))
        .then((capture) => {
          if (superseded()) {
            capture.stop();
            return;
          }
          mic = capture;
          micBtn.disabled = false;
        })
        .catch((err: unknown) => {
          setStatus(
            err instanceof Error ? `microphone unavailable: ${err.message}` : "microphone unavailable",
            "error",
          );
        });
    },
    onTurn: upsertTurn,
    onFloor: showFloor,
    onWarning: (message) => showWarning(message),
    onInterrupted: (speaker) => (speaker ? lastLineOf.get(speaker) : lastClientLine)?.classList.add("interrupted"),
    onError: (message) => setStatus(message, "error"),
    onClose: () => {
      if (!stopping) void stop("the meeting ended");
    },
  });
}

async function stop(
  reason?: string,
  kind: StatusKind = "idle",
  opts: { closeTab?: boolean } = {},
): Promise<void> {
  generation += 1;
  if (stopping) return;
  stopping = true;
  stopBtn.disabled = true;
  micBtn.disabled = true;
  setStatus(opts.closeTab ? "ending meeting & saving transcript…" : (reason ?? "ending meeting…"), opts.closeTab ? "busy" : kind);

  mic?.stop();
  mic = null;
  setMuted(false);

  const id = sessionId;
  const tok = stopToken;
  sessionId = null;
  stopToken = null;
  const ended = generation;
  let chatId: string | null = null;
  if (id) {
    chatId = await endOnServer(id, tok);
  }

  socket?.close();
  socket = null;
  await Promise.all(rooms.map((r) => r.disconnect().catch(() => {})));
  rooms = [];

  cancelAnimationFrame(raf);
  raf = 0;
  for (const [sp, m] of meters.entries()) {
    void m.ctx.close();
    meters.delete(sp);
  }
  for (const ref of tiles.values()) {
    ref.video.srcObject = null;
    delete ref.tile.dataset.live;
    delete ref.tile.dataset.speaking;
  }
  showFloor(null);

  const isEmbedded = window.parent !== window;
  if (isEmbedded) {
    try {
      window.parent.postMessage({ type: "ffc:avatar-ended", chat_id: chatId }, "*");
    } catch {
      /* ignore cross-origin postMessage errors */
    }
  } else if (chatId && window.opener && !window.opener.closed) {
    try {
      window.opener.postMessage({ type: "ffc:avatar-ended", chat_id: chatId }, "*");
    } catch {
      /* ignore cross-origin postMessage errors */
    }
  }

  if (opts.closeTab && !isEmbedded) {
    window.close();
  }

  if (generation === ended) {
    setStatus(
      chatId
        ? "meeting ended — saved to your Open WebUI chat; you can close this window"
        : (reason ?? "meeting ended"),
      kind,
    );
  }
  startBtn.disabled = false;
  stopping = false;
}

function setMuted(muted: boolean): void {
  micMuted = muted;
  mic?.setMuted(muted);
  micBtn.setAttribute("aria-pressed", String(muted));
  micBtn.textContent = muted ? "Unmute mic" : "Mute mic";
}

async function endOnServer(id: string, tok: string | null): Promise<string | null> {
  try {
    const response = await fetch(apiUrl("api/session/stop"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: id, stop_token: tok }),
    });
    if (response.status !== 200) return null;
    const body = (await response.json()) as { openwebui_chat_id?: string | null };
    return body.openwebui_chat_id ?? null;
  } catch {
    return null;
  }
}

window.addEventListener("pagehide", () => {
  if (!sessionId) return;
  navigator.sendBeacon?.(
    apiUrl("api/session/stop"),
    new Blob([JSON.stringify({ session_id: sessionId, stop_token: stopToken })], { type: "application/json" }),
  );
});

startBtn.addEventListener("click", () => {
  transcriptEl.textContent = "";
  lastLineOf.clear();
  lines.clear();
  void start();
});
stopBtn.addEventListener("click", () => void stop(undefined, "idle", { closeTab: true }));
micBtn.addEventListener("click", () => setMuted(!micMuted));

window.addEventListener("message", (e) => {
  const d = e.data as { type?: string } | null;
  if (d?.type === "ffc:avatar-close") {
    void stop(undefined, "idle", { closeTab: true });
  }
});

// Start the call immediately when the page is opened.
void start();
