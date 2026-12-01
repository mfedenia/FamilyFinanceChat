/**
 * The browser's leg of the session websocket. Mic audio goes up; transcripts,
 * floor state, warnings, and errors come down. Avatar audio/video arrive over
 * LiveKit directly.
 */
import type { ClientMessage, ServerMessage, Speaker, Turn } from "../../shared/messages";

export interface SessionSocketHandlers {
  onReady: () => void;
  onTurn: (turn: Turn) => void;
  onInterrupted: (speaker?: Speaker) => void;
  onWarning?: (message: string) => void;
  onError: (message: string) => void;
  onClose: () => void;
  onFloor?: (speaker: Speaker, why?: string) => void;
}

export interface SessionSocket {
  sendMicAudio: (base64: string) => void;
  close: () => void;
}

export function openSessionSocket(
  wsPath: string,
  handlers: SessionSocketHandlers,
): SessionSocket {
  // Resolve relative to current page path so both `/` and `/avatar/` work.
  const rel = wsPath.replace(/^\/+/, "");
  const httpUrl = new URL(rel, location.href);
  httpUrl.protocol = httpUrl.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(httpUrl.href);
  let closedByUs = false;

  ws.onmessage = (event: MessageEvent<string>) => {
    let msg: ServerMessage;
    try {
      msg = JSON.parse(event.data) as ServerMessage;
    } catch {
      return;
    }
    switch (msg.type) {
      case "ready":
        handlers.onReady();
        break;
      case "turn":
        handlers.onTurn(msg);
        break;
      case "interrupted":
        handlers.onInterrupted(msg.speaker);
        break;
      case "warning":
        handlers.onWarning?.(msg.message);
        break;
      case "error":
        handlers.onError(msg.message);
        break;
      case "floor":
        handlers.onFloor?.(msg.speaker, msg.why);
        break;
    }
  };

  ws.onerror = () => handlers.onError("lost connection to the server");
  ws.onclose = () => {
    if (!closedByUs) handlers.onClose();
  };

  const send = (payload: ClientMessage) => {
    if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload));
  };

  return {
    sendMicAudio: (audio) => send({ type: "mic_audio", audio }),
    close: () => {
      closedByUs = true;
      send({ type: "stop" });
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) ws.close();
    },
  };
}
