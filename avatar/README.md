# FamilyFinanceChat — Live Avatar Service

Real-time voice + video client simulator for UW-Madison **FIN 602** advising practice and exams: **OpenAI GPT-Live (`gpt-live-1.1`)** driving **HeyGen LiveAvatar (LITE mode)**, dynamically configured from **Open WebUI** model presets and Knowledge Bases with zero Open WebUI core changes.

> **For professors & TAs:** See [PROFESSOR_GUIDE.md](./PROFESSOR_GUIDE.md) for the no-code Open WebUI setup checklist.

```
                         ┌───────────────────────────┐
                 ws      │       orchestrator        │   ws    ┌──────────────┐
   mic audio ───────────►│        (server/)          │◄───────►│  GPT-Live    │ (1 per avatar)
   transcripts/floor ◄───│                           │         │ (gpt-live-1.1)
                         │  audio ──► media server   │         └──────────────┘
                         │  floor ──► Decisions API (gpt-6-luna)
                         │  RAG   ──► Open WebUI (+ local-KB fallback)
                         └─────────────┬─────────────┘
  ┌──────────┐                         │ ws (LITE session)
  │ browser  │        LiveKit          ▼
  │ (web/)   │◄────────────────►┌─────────────┐
  └──────────┘   avatar A/V     │ LiveAvatar  │
                                └─────────────┘
```

The browser never holds an API key. It receives LiveKit credentials for each avatar plus a single-use ticketed WebSocket (`/ws/:sessionId?ticket=...`) for mic audio, live transcripts, floor indicators, and session warnings.

---

## Key Capabilities

- **Zero-code Open WebUI scenarios (`server/src/scenario.ts`):** Any Open WebUI model preset works out of the box using a 3-tier fail-safe resolver:
  1. **Explicit config:** `AVATARS: Tony (male), Antonella (female)` one-liner, `<!-- avatar-config {...} -->` JSON block, or `meta.avatar_config`.
  2. **Cached auto-extraction:** Extracts 1–4 characters, roles, aliases, floor-routing topics, and spoken personas via `gpt-6-luna` (cached by SHA-256 of prompt + count). Instructors can also force an exact count with a model tag (`avatars:1`, `avatars:2`).
  3. **Fail-safe fallback:** Falls back to single-avatar mode using `model.name` + full `params.system` if extraction fails, so an exam session never fails to start.
- **1 to N dynamic avatars (`server/src/couple.ts`, `web/src/couple.ts`):**
  - **1 avatar:** Direct full-duplex voice mode (skips floor-decision API).
  - **2+ avatars:** Name detection + OpenAI Decisions API (`gpt-6-luna`) floor routing, chime-ins, spouse handoffs, backchannel preservation, barge-in cutoffs, and a 1.6s silence-recovery nudge.
- **2-stage RAG with exam-safe fallback (`server/src/openwebui.ts`):**
  1. Preloads attached Open WebUI Knowledge Base text into startup instructions (up to `OPENWEBUI_KNOWLEDGE_MAX_CHARS`, default 32 KB).
  2. On delegated turns, queries Open WebUI's `POST /api/v1/retrieval/query/collection` (automatically supplemented/backed up by in-memory `searchLocalKnowledge()` over the full KB files if Open WebUI's reranker rate-limits or returns sparse hits) and passes compact snippets (`≤ 1,200` chars) directly to `gpt-live-1.1` as `commentary` — no extra text-model round trip.
- **Exam security & durability (`server/src/index.ts`, `server/src/registry.ts`):**
  - Mandatory Open WebUI student auth (`REQUIRE_AUTH=true` → `401`).
  - Per-student model access verification (`ENFORCE_MODEL_ACCESS=true` → `403` for hidden/private exams).
  - Single-use 60s WebSocket tickets + constant-time `stop_token` verification.
  - Per-student session replacement, global concurrency cap (`MAX_CONCURRENT_SESSIONS=20` → `503`), 30-minute hard duration cap with 2-minute advance warning, and 120s idle watchdog.
  - Automatic Open WebUI chat write-back with 3× retry + atomic local JSON backup in `TRANSCRIPTS_DIR` (text only; audio is never stored).
- **Automatic starter button sync:** `syncAvatarSuggestionPrompts()` runs on boot and every 60s to ensure any Open WebUI model with `avatar_banner` or `talk_with_avatar` enabled gets a one-click **"🎥 Talk to \<Name\> face to face"** starter card.

---

## Quickstart (Local Dev)

Requirements: Node ≥ 20.12, pnpm, `LIVEAVATAR_API_KEY`, and `OPENAI_API_KEY`.

```bash
cd avatar
cp .env.example .env   # fill in LIVEAVATAR_API_KEY, OPENAI_API_KEY, OPENWEBUI_*
pnpm install
pnpm dev               # server on :8787, Vite web on :5173
```

Install/update the Open WebUI Functions (`avatar_banner` + `talk_with_avatar`) and sample `family-beckham` model (`gpt-6-luna`):

```bash
pnpm openwebui:setup
```

---

## Production Deployment (Docker + Caddy)

`avatar` is configured as a service in the root [docker-compose.yml](../docker-compose.yml) and routed behind Caddy at `/avatar/` in [proxy/Caddyfile](../proxy/Caddyfile):

```bash
docker compose up -d --build avatar proxy
AVATAR_APP_URL=https://$PUBLIC_HOSTNAME/avatar pnpm --dir avatar openwebui:setup
```

The frontend is built with `base: "./"` (`web/vite.config.ts`) and uses relative API/WebSocket URLs, so it works identically at `/` and `/avatar/`.

---

## Verification & Tests

```bash
cd avatar
pnpm typecheck                       # server + web TypeScript check
pnpm build                           # production Vite bundle (web/dist)
npx tsx --test server/test/*.test.ts # 16 unit & integration tests (no network)
```
