"""
title: Talk with avatar
author: FamilyFinanceChat
version: 0.3.0
required_open_webui_version: 0.6.0
description: Opens the spoken avatar meeting in an in-page modal for the family you are chatting with.
icon_url: data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJjdXJyZW50Q29sb3IiIHN0cm9rZS13aWR0aD0iMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cmVjdCB4PSI5IiB5PSIyIiB3aWR0aD0iNiIgaGVpZ2h0PSIxMiIgcng9IjMiLz48cGF0aCBkPSJNNSAxMWE3IDcgMCAwIDAgMTQgMCIvPjxwYXRoIGQ9Ik0xMiAxOHY0Ii8+PC9zdmc+
"""

# Open WebUI Action Function (extension surface: Functions). Attached to the
# family model presets via meta.actionIds by scripts/openwebui-setup.mjs, so
# the button shows under replies from those models only.

import json
from urllib.parse import quote, urlsplit

from pydantic import BaseModel, Field

CLOSE_MSG = "ffc:avatar-close"
ENDED_MSG = "ffc:avatar-ended"


class Action:
    class Valves(BaseModel):
        AVATAR_APP_URL: str = Field(
            default="http://localhost:5173",
            description="Where the avatar app is served, as the student's browser sees it.",
        )
        MODEL_PREFIX: str = Field(
            default="family-",
            description="Family model ids are this prefix plus the avatar app's family id.",
        )

    def __init__(self):
        self.valves = self.Valves()

    async def action(
        self,
        body: dict,
        __user__=None,
        __model__=None,
        __chat_id__=None,
        __event_emitter__=None,
        __event_call__=None,
    ):
        model_id = (body or {}).get("model") or (__model__ or {}).get("id") or ""
        prefix = self.valves.MODEL_PREFIX
        family = model_id[len(prefix):] if prefix and model_id.startswith(prefix) else model_id
        name = (__model__ or {}).get("name") or family or "the family"
        chat_id = __chat_id__ or (body or {}).get("chat_id") or ""
        qs = f"family={quote(family)}" + (f"&chat_id={quote(str(chat_id))}" if chat_id else "")
        url = f"{self.valves.AVATAR_APP_URL.rstrip('/')}/?{qs}"

        if __event_call__ is None:
            return

        parts = urlsplit(self.valves.AVATAR_APP_URL)
        origin = f"{parts.scheme}://{parts.netloc}"

        code = f"""
const allowed = {json.dumps(origin)};
const u = new URL({json.dumps(url)});
if (!u.searchParams.get("chat_id")) {{
  const m = /^\\/c\\/([^\\/?#]+)/.exec(location.pathname);
  if (m) u.searchParams.set("chat_id", decodeURIComponent(m[1]));
}}
u.searchParams.set("embed", "1");
const t = localStorage.getItem("token");
if (t) u.hash = "owui_token=" + encodeURIComponent(t);

if (typeof window.__ffcOpenAvatarModal === "function") {{
  window.__ffcOpenAvatarModal(u.href);
  return "opened";
}}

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
    const clickLink = (href) => {{
      const a = document.createElement("a");
      a.href = href;
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      a.remove();
    }};
    if (location.pathname === target) {{
      clickLink("/");
      setTimeout(() => clickLink(target), 120);
    }} else {{
      clickLink(target);
    }}
  }}
}};

const onMsg = (e) => {{
  const d = e.data || {{}};
  if (d.type !== {json.dumps(ENDED_MSG)} || e.origin !== allowed) return;
  window.removeEventListener("message", onMsg);
  finishClose(d.chat_id || null);
}};
window.addEventListener("message", onMsg);

const requestClose = () => {{
  if (closing) return;
  closing = true;
  closeBtn.disabled = true;
  closeBtn.style.opacity = "0.5";
  try {{ iframe.contentWindow?.postMessage({{ type: {json.dumps(CLOSE_MSG)} }}, allowed); }} catch (err) {{}}
  fallbackTimer = setTimeout(() => {{ window.removeEventListener("message", onMsg); finishClose(null); }}, 5000);
}};
closeBtn.addEventListener("click", requestClose);
backdrop.addEventListener("click", (ev) => {{ if (ev.target === backdrop) requestClose(); }});

card.append(closeBtn, iframe);
backdrop.append(card);
document.body.append(backdrop);
return "opened";
"""
        await __event_call__({"type": "execute", "data": {"code": code}})

        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"Opened the avatar meeting with {name}",
                        "done": True,
                    },
                }
            )
