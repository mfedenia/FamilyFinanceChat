"""
title: Avatar banner
author: FamilyFinanceChat
version: 0.6.0
required_open_webui_version: 0.6.0
description: Shows the "Talk to them face to face" banner once per chat and opens the avatar meeting in an in-page modal.
"""

# Open WebUI Filter Function (extension surface: Functions). Attached to the
# family model presets via meta.filterIds by scripts/openwebui-setup.mjs.
#
# Shows the large "Talk to them face to face" banner ONCE (on the first reply
# of a chat) rather than repeating it under every message. Clicking the button
# opens the avatar app in an in-page modal popup (with a top-right × button)
# and saves the transcript back into the same Open WebUI chat on End / ×.

import asyncio
import html
import json
import re
from urllib.parse import quote, urlsplit

from pydantic import BaseModel, Field

OPEN_MSG = "ffc:open-avatar"
ACK_MSG = "ffc:open-avatar:ack"
CLOSE_MSG = "ffc:avatar-close"
ENDED_MSG = "ffc:avatar-ended"
AUTO_OPEN_PATTERNS = (
    re.compile(r"^talk to .+ face to face$", re.I),
    re.compile(r"^start face-to-face avatar meeting$", re.I),
    re.compile(r"^talk to the avatar$", re.I),
    re.compile(r"^\[open avatar meeting\]$", re.I),
)


def _modal_helper_js(origin: str) -> str:
    return f"""
const allowed = {json.dumps(origin)};
document.getElementById("ffc-avatar-topbar")?.remove();

if (window.__ffcAvatarModalVer !== "v6") {{
  window.__ffcAvatarModalVer = "v6";
  window.__ffcSpaNavigate = (path) => {{
    const clickLink = (href) => {{
      const a = document.createElement("a");
      a.href = href;
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      a.remove();
    }};
    if (location.pathname === path) {{
      // Bounce through "/" via SvelteKit's client router so the chat view
      // re-fetches the updated messages WITHOUT a full window reload (which
      // would wipe out this modal listener).
      clickLink("/");
      setTimeout(() => clickLink(path), 120);
    }} else {{
      clickLink(path);
    }}
  }};
  window.__ffcOpenAvatarModal = (rawUrl) => {{
    let u;
    try {{ u = new URL(rawUrl); }} catch (err) {{ return false; }}
    if (u.origin !== allowed) return false;
    if (!u.searchParams.get("chat_id")) {{
      const m = /^\\/c\\/([^\\/?#]+)/.exec(location.pathname);
      if (m) u.searchParams.set("chat_id", decodeURIComponent(m[1]));
    }}
    u.searchParams.set("embed", "1");
    const t = localStorage.getItem("token");
    if (t) u.hash = "owui_token=" + encodeURIComponent(t);

    document.getElementById("ffc-avatar-modal")?.remove();

    const backdrop = document.createElement("div");
    backdrop.id = "ffc-avatar-modal";
    backdrop.style.cssText =
      "position:fixed;inset:0;z-index:99999;background:rgba(5,7,12,0.78);backdrop-filter:blur(4px);" +
      "display:flex;align-items:center;justify-content:center;padding:16px;";

    const card = document.createElement("div");
    card.style.cssText =
      "position:relative;width:min(1200px,95vw);height:min(860px,92vh);background:#0b0d12;" +
      "border-radius:16px;overflow:hidden;box-shadow:0 24px 64px rgba(0,0,0,0.65);border:1px solid #232a39;";

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.title = "End meeting and close";
    closeBtn.setAttribute("aria-label", "End meeting and close");
    closeBtn.textContent = "\\u00d7";
    closeBtn.style.cssText =
      "position:absolute;top:12px;right:12px;z-index:10;width:36px;height:36px;border-radius:999px;" +
      "border:1px solid rgba(255,255,255,0.2);background:rgba(15,23,42,0.85);color:#fff;" +
      "font:600 22px/1 system-ui,sans-serif;cursor:pointer;display:flex;align-items:center;justify-content:center;";

    const iframe = document.createElement("iframe");
    iframe.src = u.href;
    iframe.allow = "microphone; camera; autoplay; display-capture";
    iframe.style.cssText = "width:100%;height:100%;border:0;display:block;background:#0b0d12;";

    let closing = false;
    let fallbackTimer = null;
    const finishClose = (chatId) => {{
      if (fallbackTimer) clearTimeout(fallbackTimer);
      backdrop.remove();
      if (typeof chatId === "string" && chatId) {{
        const target = "/c/" + encodeURIComponent(chatId);
        window.__ffcSpaNavigate(target);
      }}
    }};

    const requestClose = () => {{
      if (closing) return;
      closing = true;
      closeBtn.disabled = true;
      closeBtn.style.opacity = "0.5";
      try {{
        iframe.contentWindow?.postMessage({{ type: {json.dumps(CLOSE_MSG)} }}, allowed);
      }} catch (err) {{}}
      fallbackTimer = setTimeout(() => finishClose(null), 5000);
    }};

    closeBtn.addEventListener("click", requestClose);
    backdrop.addEventListener("click", (ev) => {{
      if (ev.target === backdrop) requestClose();
    }});
    window.__ffcAvatarFinishClose = finishClose;

    card.append(closeBtn, iframe);
    backdrop.append(card);
    document.body.append(backdrop);
    return true;
  }};

  window.addEventListener("message", (e) => {{
    const d = e.data || {{}};
    if (d.type === {json.dumps(ENDED_MSG)} && e.origin === allowed) {{
      if (typeof window.__ffcAvatarFinishClose === "function") {{
        window.__ffcAvatarFinishClose(d.chat_id || null);
      }} else {{
        document.getElementById("ffc-avatar-modal")?.remove();
        if (typeof d.chat_id === "string" && d.chat_id) {{
          const target = "/c/" + encodeURIComponent(d.chat_id);
          window.__ffcSpaNavigate(target);
        }}
      }}
      return;
    }}
    if (d.type !== {json.dumps(OPEN_MSG)} || typeof d.url !== "string") return;
    const opened = window.__ffcOpenAvatarModal(d.url);
    if (e.source) e.source.postMessage({{ type: {json.dumps(ACK_MSG)}, opened: !!opened }}, "*");
  }});
}}
"""


class Filter:
    class Valves(BaseModel):
        AVATAR_APP_URL: str = Field(
            default="http://localhost:5173",
            description="Where the avatar app is served, as the student's browser sees it (e.g. https://your-host/avatar).",
        )
        MODEL_PREFIX: str = Field(
            default="",
            description="Optional prefix filter (leave empty so any model with this Filter enabled works).",
        )

    def __init__(self):
        self.valves = self.Valves()

    def _model_id(self, body: dict, model: dict):
        model_id = (body or {}).get("model") or (model or {}).get("id") or ""
        if not model_id:
            return None
        prefix = self.valves.MODEL_PREFIX
        if prefix and not model_id.startswith(prefix):
            return None
        return model_id

    def _avatar_url(self, model_id: str, chat_id: str = "") -> str:
        qs = f"model={quote(model_id)}" + (f"&chat_id={quote(str(chat_id))}" if chat_id else "")
        return f"{self.valves.AVATAR_APP_URL.rstrip('/')}/?{qs}"

    async def _install_listener(self, event_call, open_url: str | None = None) -> None:
        """Install the in-page modal helper, and optionally open the modal immediately."""
        if event_call is None:
            return
        parts = urlsplit(self.valves.AVATAR_APP_URL)
        origin = f"{parts.scheme}://{parts.netloc}"
        tail = (
            f'window.__ffcOpenAvatarModal({json.dumps(open_url)}); return "opened";'
            if open_url
            else 'return "installed";'
        )
        code = _modal_helper_js(origin) + "\n" + tail
        try:
            await asyncio.wait_for(event_call({"type": "execute", "data": {"code": code}}), timeout=3)
        except Exception:
            pass

    def _is_auto_open_trigger(self, body: dict) -> bool:
        messages = (body or {}).get("messages") or []
        if not messages:
            return False
        last = messages[-1]
        if not isinstance(last, dict) or last.get("role") != "user":
            return False
        content = last.get("content")
        if not isinstance(content, str):
            return False
        text = content.strip()
        return any(p.match(text) for p in AUTO_OPEN_PATTERNS)

    async def inlet(self, body: dict, __event_call__=None, __model__=None, __chat_id__=None) -> dict:
        model_id = self._model_id(body, __model__)
        if model_id is not None:
            chat_id = __chat_id__ or (body or {}).get("chat_id") or ""
            open_url = self._avatar_url(model_id, str(chat_id)) if self._is_auto_open_trigger(body) else None
            await self._install_listener(__event_call__, open_url=open_url)
        return body

    async def outlet(self, body: dict, __event_emitter__=None, __event_call__=None, __model__=None, __chat_id__=None) -> dict:
        model_id = self._model_id(body, __model__)
        if model_id is None or __event_emitter__ is None:
            return body
        await self._install_listener(__event_call__)

        # Show the banner once per chat (on the first assistant reply only).
        assistant_turns = sum(
            1 for m in ((body or {}).get("messages") or []) if isinstance(m, dict) and m.get("role") == "assistant"
        )
        if assistant_turns > 1:
            return body

        meta = ((__model__ or {}).get("info") or {}).get("meta") or {}
        people = meta.get("avatar_members") or (__model__ or {}).get("name") or "your client"
        chat_id = __chat_id__ or (body or {}).get("chat_id") or ""
        url = self._avatar_url(model_id, str(chat_id))

        await __event_emitter__(
            {"type": "embeds", "data": {"embeds": [banner_html(url, people)], "replace": True}}
        )
        return body


def banner_html(url: str, people: str) -> str:
    p = html.escape(people)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
  html,body{{margin:0;padding:0;background:transparent;font-family:system-ui,-apple-system,"Segoe UI",sans-serif}}
  .b{{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin:4px 2px 8px;padding:16px 18px;border-radius:16px;
     background:linear-gradient(135deg,#1d4ed8,#7c3aed);color:#fff;box-shadow:0 6px 20px #1d4ed844}}
  .i{{font-size:34px;line-height:1}}
  .t{{flex:1;min-width:200px}}
  .t b{{display:block;font-size:18px}}
  .t span{{font-size:14px;opacity:.9}}
  button.go{{border:0;cursor:pointer;background:#fff;color:#1e1b4b;font:700 16px system-ui,sans-serif;padding:12px 22px;
        border-radius:12px;white-space:nowrap;box-shadow:0 2px 8px #0003}}
  button.go:hover{{background:#e0e7ff}}
  .note{{flex-basis:100%;font-size:13px;background:#0003;border-radius:8px;padding:6px 10px;display:none}}
</style></head><body>
<div class="b">
  <div class="i">🎥</div>
  <div class="t"><b>Talk to {p} face to face</b><span>Opens the video meeting right here — speak out loud, then press End or × to save to this chat.</span></div>
  <button class="go" id="go" type="button">Talk to the avatar →</button>
  <div class="note" id="note"></div>
</div>
<script>
  const URL_ = {json.dumps(url)};
  const note = document.getElementById("note");
  const h = () => parent.postMessage({{ type: "iframe:height", height: document.documentElement.scrollHeight }}, "*");
  const say = (t) => {{ note.textContent = t; note.style.display = "block"; h(); }};
  document.getElementById("go").addEventListener("click", () => {{
    let acked = false;
    const onAck = (e) => {{
      const d = e.data || {{}};
      if (d.type !== {json.dumps(ACK_MSG)}) return;
      acked = true;
      removeEventListener("message", onAck);
      if (!d.opened) say("Could not open the video meeting popup. Try reloading this page or using the microphone button below.");
    }};
    addEventListener("message", onAck);
    parent.postMessage({{ type: {json.dumps(OPEN_MSG)}, url: URL_ }}, "*");
    setTimeout(() => {{
      if (acked) return;
      removeEventListener("message", onAck);
      say("Not connected yet (this happens after reloading the page). Send any message, then press the button again — or use the microphone button under this reply.");
    }}, 800);
  }});
  addEventListener("load", h); addEventListener("resize", h); h();
</script>
</body></html>"""
