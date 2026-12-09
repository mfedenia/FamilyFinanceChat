# FamilyFinanceChat

**Repository:** https://github.com/mfedenia/FamilyFinanceChat

A teaching platform for UW-Madison **FIN 602**. Students practise client-facing financial advising
with AI clients that know the course case documents. They can type in a chat, or, new this
semester, **talk face to face with live video avatars** of the clients. Instructors read the
transcripts in a grading dashboard that scores question quality on seven dimensions and rates the
Ability–Benevolence–Integrity (ABI) trust shown in each conversation.

The platform runs as a set of Docker containers on a GCP VM, built **on top of**
[Open WebUI](https://github.com/open-webui/open-webui). Open WebUI is a dependency, not code we
own: every customisation uses a documented extension point (Functions, the REST API, environment
configuration, or a separate container). See
[`capstone_fall2026/COMPATIBILITY_POLICY.md`](capstone_fall2026/COMPATIBILITY_POLICY.md).

---

## What we built in Fall 2026

| Area | What changed this semester |
|---|---|
| **Live avatar practice** (new) | [`avatar/`](avatar/): real-time voice and video clients. OpenAI GPT-Live drives HeyGen LiveAvatar. Supports 1–4 avatars (e.g. a married couple who take turns), is configured from Open WebUI model presets with no code, grounds answers in the course Knowledge Base, and saves every meeting back to Open WebUI as a chat so it can be graded. |
| **Upgrades without forking** | Removed the last forked Open WebUI code (A6). Pinned every image version; production now runs Open WebUI **v0.13.4**. Wrote a step-by-step upgrade runbook (A13). |
| **CI and guards** | GitHub Actions run an API smoke test on every push (A3), plus compatibility guards that block forbidden patterns, Caddyfile validation, and gitleaks secret scanning (A4). |
| **Hosting and security** | Caddy reverse proxy with automatic HTTPS as the only public entry point. Instructor login protects the grading dashboard (A16). |
| **Grading dashboard** | Moved into its own Docker container behind the proxy instead of running on a laptop (A15). Refresh is asynchronous, with progress reporting and score caching (A17). The rubric and ABI arithmetic are covered by unit tests (A21). |
| **Operations** | Consistent production backups, a safe restore procedure, and a restore drill (A2). Alerts on `/ready`, memory, and chat error rate (A20). Open WebUI's built-in OpenTelemetry metrics are exported to Prometheus. |
| **Retrieval (RAG)** | Retired the standalone ChromaDB pipeline, leaving one retrieval path: native Open WebUI with Qdrant (A22). Set up the 2027 Beckham case Knowledge Bases. Moved reranking to hosted Cohere because the CPU reranker took 30–160 s per search. |
| **Measurement** | Latency benchmarks for AI responses across models ([`scripts/avatar_benchmarks/`](scripts/avatar_benchmarks/), B4). |

---

## How the code works

```
                               Internet (HTTPS)
                                      │
                             ┌────────▼────────┐
                             │  proxy (Caddy)  │  TLS, routing, instructor login
                             └─┬──────┬──────┬─┘
                    /          │      │      │  /avatar/
          ┌────────────────────▼┐  /grading/ ┌▼──────────────────────────┐
          │     Open WebUI      │     │      │  avatar (Node/TypeScript) │──► OpenAI GPT-Live
          │  chat, auth, models,│◄────┼──────│  reads model presets + KB │──► HeyGen LiveAvatar
          │  Knowledge Bases    │ REST│      │  writes transcripts back  │       (LiveKit A/V)
          └──┬──────────┬───────┘     │      └───────────────────────────┘
             │          │      ┌──────▼──────┐
          Qdrant      Valkey   │   grading   │  FastAPI + React: pulls chats over
          (RAG)     (sessions) │  dashboard  │  the REST API, scores questions + ABI
                               └─────────────┘
   Monitoring: Chat Metrics Filter → Pushgateway, OpenTelemetry collector, cAdvisor,
               metrics-exporter (/ready) → Prometheus → Grafana (/grafana/) + alerts
```

**Text practice.** A student opens an Open WebUI model preset (for example *The Beckhams*) whose
system prompt sets the client role-play. Open WebUI decides when to search the attached Knowledge
Base, which is stored in Qdrant and reranked by Cohere, and answers using the case documents.

**Avatar practice** ([`avatar/README.md`](avatar/README.md)). An Open WebUI Filter and Action
(`avatar_banner`, `talk_with_avatar`) add a **"🎥 Talk to … face to face"** button to the models
that have the avatar enabled. Clicking it passes the student's Open WebUI session to the avatar
service, which then:

1. checks the student's login and access to that model;
2. reads the model's system prompt and works out the cast of 1–4 characters from an `AVATARS:`
   line, a JSON block, or LLM extraction, falling back to a single avatar if that fails;
3. preloads the Knowledge Base text and queries Open WebUI retrieval during the call, with a local
   fallback if retrieval fails;
4. opens one GPT-Live voice session and one LiveAvatar video session per character. With two or
   more characters, a floor manager decides who speaks next;
5. saves the transcript to the student's Open WebUI chat after every turn, so it shows up in the
   grading dashboard like any text chat. Audio is never stored.

**Grading** ([`grading_feature/`](grading_feature/)). The backend pulls chats through the Open WebUI
REST API, scores each student question on seven dimensions and the ABI rubric, caches the scores,
and serves the React dashboard at `/grading/`.

**Monitoring** ([`monitoring/`](monitoring/)). Prometheus collects chat, container, health, and
OpenTelemetry metrics. Grafana shows them at `/grafana/`, and alert rules cover availability,
memory, and errors.

Full architecture and data flow: [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Set-up

The complete guide, including VM sizing, DNS and firewall, every environment variable, and common
errors, is [SETUP.md](SETUP.md). The short version on a prepared Linux VM with Docker Compose
v2.24.4 or later:

```bash
git clone https://github.com/mfedenia/FamilyFinanceChat.git
cd FamilyFinanceChat

# Create .env, grading_feature/.env and the instructor logins: SETUP.md, step 2
cp avatar/.env.example avatar/.env  # fill in LIVEAVATAR_API_KEY, OPENAI_API_KEY, OPENWEBUI_*

docker compose up -d --build      # whole stack, including avatar and proxy
```

Then, once Open WebUI is up:

1. **Create the admin account** at `https://<PUBLIC_HOSTNAME>/`, generate an API key under
   *Settings → Account → API Keys*, and put it in `grading_feature/.env` and `avatar/.env` as
   `OPENWEBUI_API_KEY`.
2. **Install the Chat Metrics Filter Function** as described in SETUP.md.
3. **Install the avatar Functions:**
   ```bash
   AVATAR_APP_URL=https://<PUBLIC_HOSTNAME>/avatar pnpm --dir avatar openwebui:setup
   ```
4. **Enable avatars on a model.** In *Workspace → Models → Edit*, tick the `Avatar banner` filter
   and the `Talk with avatar` action. Optionally put `AVATARS: Tony (male), Antonella (female)` at
   the top of the system prompt. The no-code checklist for instructors is
   [`avatar/PROFESSOR_GUIDE.md`](avatar/PROFESSOR_GUIDE.md).
**Local avatar development** (Node ≥ 20.12 and pnpm):

```bash
cd avatar && cp .env.example .env && pnpm install && pnpm dev   # server :8787, web :5173
```

**Tests:**

```bash
python -m pytest tests/                       # scoring, refresh API, metrics filter, smoke tooling
cd avatar && pnpm typecheck && npx tsx --test server/test/*.test.ts
```

Upgrading Open WebUI: follow the runbook in SETUP.md. Do not edit Open WebUI itself.

---

## What works & what doesn't

> *Team: please review and expand this section.*

**Works**

- Text practice with RAG over the 2027 Beckham case documents.
- Live avatar practice with one or two clients, with the transcript saved for grading.
- The grading dashboard, hosted behind the proxy with an instructor login.
- HTTPS, CI smoke tests and guards, backups and restore, monitoring, and alerting.

**Doesn't work yet / known issues**

- Some parts of the deployment are still manual. For example, the Chat Metrics Filter has to be
  installed by hand.
- The production VM does not fully match `main`. See
  [`docs/memory/vm-state-differs-from-repo.md`](docs/memory/vm-state-differs-from-repo.md).
- The grading dashboard treats avatar transcripts like ordinary text chats. It has no spoken-session
  view and no metrics for speech.
- Avatar sessions depend on external services (OpenAI, HeyGen), so cost, latency, and occasional
  retrieval misses need more evaluation.
- Some documentation (screenshots, click-paths) is still being checked against the current
  Open WebUI interface.

---

## What we would work on next

> *Team: please review and expand this section.*

**Grading system and dashboard integration**

- **Integrate avatar sessions into the grading dashboard.** Avatar transcripts already reach
  Open WebUI as chats. Next, the dashboard should recognise them as spoken sessions, show them
  alongside text sessions, and let instructors filter and compare by modality.
- **Spoken-session metrics:** interruptions, talk-time ratio, hesitation, and similar measures
  that only show up in speech, captured per session and shown with the existing scores.
- **Grading for multi-client sessions:** score how the student handles a couple, for example
  whether they bring both spouses in and resolve disagreements.
- **Rubric and scoring improvements:** check the seven question dimensions and the ABI rubric
  against instructor judgement, make the rubric editable without code changes, and make the
  scores easier to explain.
- **Instructor workflow:** student feedback views, exporting scores to the course gradebook,
  per-assignment and per-scenario views, and replacing basic auth with campus SSO.

**Platform and avatar**

- Automate more of the deployment and keep the VM in line with the repository.
- **Alerting: keep or drop.** We added an uptime email on `/ready` and Grafana alerts for memory and
  chat errors (A20), but the instructor has not confirmed they want this. Either remove it, or build
  it out, for example by alerting when the OpenAI key runs out, which it does not catch today. See
  [HANDOFF.md](HANDOFF.md#what-we-would-do-next).
- Evaluate the avatar experience with real students: latency, cost, and learning outcomes.
- Finish the documentation pass for the next team.

Detailed priorities: [HANDOFF.md](HANDOFF.md) and
[`capstone_fall2026/PROJECT_PLAN.md`](capstone_fall2026/PROJECT_PLAN.md).

---

## Repository map

```
docker-compose.yml        # Production stack (Open WebUI v0.13.4, Qdrant, Valkey, monitoring, grading, avatar, proxy)
avatar/                   # Live avatar service: server/ (orchestrator), web/ (browser client), openwebui/ (Functions)
grading_feature/          # Grading dashboard: FastAPI backend + React frontend
proxy/                    # Caddyfile: TLS, routing, instructor login
monitoring/               # Chat Metrics Filter, health exporter, Grafana dashboards, OTel collector config
scripts/                  # Smoke test, backup, uptime alert, avatar latency benchmarks, CI guards
tests/                    # Python unit tests
tools/kb_sync/            # CLI for managing Open WebUI Knowledge Bases
docs/memory/              # Project memory: durable, non-obvious facts
capstone_fall2026/        # Semester plan, compatibility policy, avatar research track
legacy/, archive/         # Historical material; not part of the running system
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): components, data flow, configuration
- [SETUP.md](SETUP.md): installation, environment variables, upgrade runbook, common errors
- [HANDOFF.md](HANDOFF.md): decisions, known bugs, gotchas
- [avatar/README.md](avatar/README.md) and [avatar/PROFESSOR_GUIDE.md](avatar/PROFESSOR_GUIDE.md): the avatar service
- [CLAUDE.md](CLAUDE.md): working rules for this repository
- [docs/memory/](docs/memory/): project memory

## Maintainers

Primary maintainer: [@mfedenia](https://github.com/mfedenia)
