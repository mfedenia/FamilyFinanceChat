# Handoff Notes — Spring 2026

To the next team working on FamilyFinanceChat:

This document is what we wish we had when we started. Read it before touching any code.

---

## Fall 2026 update: the couple avatar meeting (2026-11-24)

Students can now talk out loud to Tony and Antonella Beckham, two video avatars, from Open
WebUI's **Talk to the avatar** button. The code is in
[`liveavatar-gpt-live-demos/`](liveavatar-gpt-live-demos/). It runs as the opt-in compose
service `avatar-app` at `/practice/` (setup: [`SETUP.md` step 12](SETUP.md#12-couple-avatar-meeting-optional)).

- **Design and status:** [`AVATAR_TRACK.md` §16](capstone_fall2026/AVATAR_TRACK.md#16-implementation-the-gpt-live-avatar-bridge-av0av7).
  The earlier single-avatar `avatar_app/` was merged into it and deleted.
- **Locally, it is still the upstream starter.** It needs no login and reads its personas
  from local files. Only the compose service turns on sign-in, Open WebUI personas, the
  time limit and metrics. Keep new behaviour behind those switches.
- **Not yet verified on the real stack:**
  - the token hand-over from Open WebUI;
  - a full spoken meeting;
  - the image build on the VM.
- **Before any real student session:** B2 consent sign-off is still required.

---

## Fall 2026 update: A13 preparation (2026-10-20)

The [A13 production upgrade runbook](SETUP.md#a13-production-upgrade-runbook-preparation)
is prepared for review. It targets the existing production Compose setting v0.11.4;
the actual running version must be inventoried on the server. This is **A13
preparation**, not a record of a completed production upgrade.

- Added a gated inventory, consistent backup procedure, per-version checks, paired
  image/data rollback, uploads protection gate and execution record to `SETUP.md`.
- `scripts/smoke_test.py --existing-token-env ENV_NAME` uses an existing account's
  Bearer token without signup. The original fresh-stack admin signup remains the
  default. Both modes keep chat/upload/retrieval assertions and print created
  resource IDs for cleanup without printing credentials or raw HTTP error bodies.
- `tests/test_smoke_test.py` covers both authentication modes, missing/empty tokens,
  401/403 without signup fallback, chat/upload/processing/retrieval failures and
  credential-safe error output using simulated HTTP responses. The smoke workflow
  runs these tests before its existing integration check.
- The current CI Compose tag is v0.9.6. CI exercises a blank database and mock model
  provider; it does not prove production data migrates to v0.11.4. Consult this PR's
  exact commit checks for the recorded automated results.

The runbook now checks the deployed checkout's ownership and Compose labels before
acting, discovers whether grading is absent, `grading-api`, or A15's `grading`, and
backs up a plain uploads directory instead of assuming it is a GCS mount. It checks
disk capacity before saving images. It requires a verified A2 live backup and retains
the distinct cold rollback archive. The acceptance steps now have a fresh Pushgateway
metric check, a saved-chat extraction comparison, and exact-ID smoke-resource cleanup.
`docker-compose.rehearsal.yml` permits isolated pinned-image API checks at v0.10.x or
v0.11.x; it does not restore production data or replace A9-A11's restored-data gates.

Local preparation validation: 25 Python tests passed; 12 runbook Bash blocks passed
syntax checks; the rehearsal Compose overlay resolved; an isolated Open WebUI v0.11.4
stack passed chat/upload/retrieval with an existing token, then cleanup removed the
verified file and knowledge base. A live local Pushgateway accepted the fresh-metric
check and rejected a stale sample. Compatibility guards and `git diff --check` passed.
No runbook deployment command was executed on the production VM.

**Still pending:** A2 restore evidence; A9–A11 restored-data rehearsals and fixed
intermediate versions; A12's recorded database decision; actual host/images/digests,
mounts and bucket protection; named P1/P2 operators; instructor-approved window;
production backup/upgrade/rollback rehearsal and execution; P2 extraction acceptance;
completed execution record. No production service, database or image was changed by
this preparation work. These pending items must not be marked complete based on CI.

The sections below preserve earlier handoff notes; their historical completion
claims do not supersede these A13 gates.

## What Was Built This Semester

### OpenWebUI Upgrade and Decoupling (biggest accomplishment)

When we inherited the project it was locked to OpenWebUI v0.6.41 because our custom code replaced three of OpenWebUI's core internal files — ~6,500 lines of forked code that had to be manually re-merged with every upstream change. Upgrading was effectively impossible.

We decoupled the project completely. The Dockerfile is now a single line. All customization happens through OpenWebUI's official plugin system (Filter Functions) and public REST API. The project can now track upstream OpenWebUI releases without any forking.

See [legacy/README.md](legacy/README.md) for the removal rationale and the commit containing the full migration record.
### ABI Trust Scoring

We implemented an Ability / Benevolence / Integrity scoring framework on top of the question quality rubric. It maps 7 rubric dimensions (scored 0–2 each) through 12 sub-dimensions to produce three trust scores and a composite ABI total. The research pipeline for this is in `archive/abi_trust_pipeline/`; the production implementation is in `grading_feature/backend/scoring_service.py`.

### Grading Dashboard

A full FastAPI + React/Vite dashboard for professors to review student interactions. It pulls data from the OpenWebUI REST API (no direct database access), scores student questions via OpenAI, and presents per-student performance breakdowns with the ABI lens. Hosted as the `grading` service in `docker-compose.yml` (frontend and API in one container, `grading_feature/Dockerfile`) and served at `https://<PUBLIC_HOSTNAME>/grading/` behind the reverse proxy's login (A16), or run locally for development — see `SETUP.md` §8–9.

### Monitoring Stack

Prometheus + Grafana + Pushgateway + cAdvisor + a custom sidecar exporter, all wired together in `docker-compose.yml`. Chat-level metrics (latency, token counts) flow through a Filter Function → Pushgateway → Prometheus → Grafana. Container-level metrics come from cAdvisor.

### Multi-Environment Infrastructure

We built staging and test Docker stacks. The staging environment was never fully validated after the OpenWebUI upgrade and has been removed. The test stack (`docker-compose.test.yml`) remains. A future team should build staging fresh once CI/CD is in place.

---

## Known Bugs and Limitations

### Filter Function must be manually re-installed after every deployment
The Chat Metrics filter (`monitoring/chat_metrics_filter.py`) is installed through the OpenWebUI admin UI and is not persisted in any config file. Every time you deploy a fresh instance you must re-install it. See `monitoring/README.md` for exact steps. Without it, Grafana shows no chat metrics.

### `rag_with_citations` prompt mode was broken — fixed 2026-08-19
In the now-retired `rag_bio_project/src/prompting.py`, `_format_context_with_indices()` had a Python f-string bug: `{{i}}` and `{{it.get(...)}}` emitted the literal text `{i} {it.get('document','')}` rather than interpolating. The effect was worse than wrong citation numbers — **citations mode dropped every retrieved document**, so the model answered with no context at all. Fixed in commit `c09f4b8`; only ever affected the custom RAG pipeline, not the native OpenWebUI RAG.

### End-to-end upgrade validation was not completed
The decoupling migration plan has one item still marked pending: a full smoke test of KB upload + chat metrics via Filter Function + grading dashboard all working together post-upgrade. We tested components individually but never ran a formal end-to-end pass.

### Duplicate scoring logic — resolved 2026-08-19
The 7-dimension rubric and ABI formulas used to be implemented twice: in `scoring_page/backend/server.js` (JavaScript) and `grading_feature/backend/scoring_service.py` (Python), kept in sync by hand. `scoring_page/` has been deleted; **the Python service is canonical.** Recover the old prototype from git history if you ever need it.

### Grading dashboard login is HTTP basic auth, not SSO
Since A16 (Nov 2026) the dashboard is reached at `https://<PUBLIC_HOSTNAME>/grading/` through the Caddy reverse proxy, which holds one basic-auth account per instructor in `proxy/grading_users.caddy` on the VM (gitignored). University SSO was not arranged this term. Accounts are managed by hand on the VM, and there is no per-instructor audit beyond the proxy's access log. The OIDC path is written down in `SETUP.md` §9. **The A16 acceptance test, a non-developer professor logging in and grading with no help, has to be done on the VM after deployment; it cannot be done from a branch.**

---

## Architectural Decisions and Why

### No Ollama
We evaluated running a local model via Ollama on the VM. The VM does not have a GPU; CPU inference was too slow for a live student experience. The historical Ollama code paths are recoverable from Git via the A22 decision; the unused standalone pipeline has been retired.

### Pushgateway for chat metrics instead of direct Prometheus scraping
OpenWebUI does not expose a `/metrics` endpoint. We considered a scraping sidecar but settled on the Filter Function + Pushgateway approach because it uses OpenWebUI's official plugin mechanism and survives upgrades. The trade-off is that Pushgateway is a single-point accumulator — if it restarts, metrics between the last scrape and the restart are lost.

### Grading uses REST API, not SQLite
The previous implementation read OpenWebUI's SQLite database directly with raw SQL. This broke every time OpenWebUI changed its schema. We migrated to the public REST API (`/api/v1/users/all`, `/api/v1/chats/all/db`) which is versioned and stable. The `--legacy` flag and stub in `extract_chats.py` have been deleted — direct SQLite reads are forbidden (policy F5), and the REST API is the only supported extraction path.

### Caddy as the reverse proxy, and basic auth as the fallback (A16)
We chose Caddy over Nginx because it obtains and renews Let's Encrypt certificates by itself. With Nginx we would need certbot, a renewal timer, and a reload hook, which is three more things to forget on a VM nobody watches. Caddy also proxies WebSockets with no extra configuration (Open WebUI streams chat replies over one), and it has bcrypt basic auth built in. The proxy is the only container published beyond localhost, and CI fails if another service in `docker-compose.yml` is published on all interfaces (`scripts/ci/compat_guards.sh`, check 6).

Open WebUI and Grafana keep their own logins and get no proxy auth: they have real user accounts, and a second basic-auth prompt in front of them would only add friction (and Grafana treats a basic-auth header as an API login). The grading dashboard has no accounts of its own, so the proxy supplies them. If the accounts file is missing, the dashboard fails closed with 401 and the rest of the site keeps working.

### GCS for file uploads
**Fall 2026 correction:** the 2026-10-17 VM inspection did not find a mount at
`/mnt/gcs/fin602`. Treat it as local VM data until the bucket and mount are
verified. The following paragraph describes the intended earlier setup.
File uploads are routed to a GCS bucket mounted at `/mnt/gcs/fin602` on the VM. This means uploads persist independently of the container lifecycle. The downside is that the GCS mount must be configured on the host before `docker compose up` — it is not handled by Docker.

### A22: one canonical retrieval path — native Open WebUI + Qdrant

Retired the disconnected ChromaDB pipeline rather than promoting it behind a
Pipelines server: no active consumer needs it, and promotion adds deployment and
maintenance work without a demonstrated benefit. Removed its executable modules,
training script and generated index. Preserved five research notebooks unchanged
in `archive/rag_bio_research/` and retained the source PDFs in place.

Use native Knowledge Base uploads or `tools/kb_sync/`. No production data or
configuration migration is needed. See [decision, evidence, validation and
historical recovery](docs/decisions/a22-retrieval.md). The archived notebooks are
research records, not a supported runtime.

---

## What We Would Do Next

**High priority:**

1. ~~**Host the grading dashboard.**~~ Done in Fall 2026: A15 containerised it, and A16 put it behind a reverse proxy with TLS and a login. What remains is SSO in place of basic auth (`SETUP.md` §9).

2. **Done in A20:** a GCP uptime check on `/ready` emails a named person (`scripts/gcp_uptime_alert.sh`), and Grafana alerts on Open WebUI memory and chat error rate. **Still open:** the chat error-rate alert is built on Open WebUI's HTTP metrics, and web-UI chats report model-provider failures (quota, bad key, outage) over the websocket after the HTTP request has already returned 200. So the most likely real failure, the OpenAI key running out, does not trip any alert. Closing that needs a different signal, e.g. a sidecar that sends a tiny chat completion every few minutes through the public API and exposes success/failure to Prometheus.

3. **Add CI/CD.** See the CI/CD section in `SETUP.md` for the recommended starting pipeline. The key insight from this semester: upgrades break things silently if there are no automated checks. A GitHub Actions workflow that builds the image and hits `/health` would catch 80% of issues with minimal effort.

**Medium priority:**

4. **Automate Filter Function installation.** The manual install-after-deploy step is fragile. Options: use the OpenWebUI REST API (`POST /api/v1/functions/`) to install it as part of a post-deploy script, or add it to a startup init container.

6. **Pin `qdrant:latest` and `cadvisor:latest`** to specific versions in `docker-compose.yml`. Unpinned images will silently upgrade on the next `docker compose pull`.

7. **Consolidate scoring logic** — eliminate the duplicate JS/Python implementations or add a comment pointing to which is canonical.

**Longer term:**

8. **Multi-tenant packaging.** The long-term goal is expanding to other courses and universities. Everything is currently single-tenant. Start with a docker-compose profile per course and think about data isolation for vector stores.

9. **Skills for financial frameworks.** OpenWebUI v0.8.0 added Skills — reusable instruction sets attachable to models, manageable from the UI. The course frameworks (ABI, financial planning rubrics) should live as Skills so a professor can update them without touching config files or asking a developer.

---

## Gotchas That Took Us a Long Time to Figure Out

The GCS warning below is historical and applies only after the mount has been
verified; the current `/mnt/gcs/fin602` path may be a plain directory.

**The vendor fork was the root of everything.** Every weird environment issue traced back to the fact that we were running a fork of OpenWebUI internals. Once we removed it, almost every mysterious startup and upgrade issue disappeared.

**Filter Functions share in-memory state between requests.** The `_state` dict in `chat_metrics_filter.py` was originally keyed by `user_id` and held synchronously. As part of task A9, it was ported to `async def` and keyed strictly by `(chat_id, message_id)` with automated stale-state pruning (requests without both IDs are rejected from timing state). Note: While in-memory state is isolated per message, Pushgateway still overwrites concurrent gauges across identical model labels within a scrape interval — full multi-user metric isolation requires counters/histograms or native OpenTelemetry export (A18).

**GCS mount must exist before Docker starts.** If the GCS bucket isn't mounted at `/mnt/gcs/fin602` when you run `docker compose up`, OpenWebUI will start but file uploads silently fail. There is no error in the logs — the upload just disappears.

**Prometheus runs as UID 65534 (nobody).** The `/opt/prometheus/data` directory must be owned by that UID or Prometheus will fail to start with a cryptic permissions error.

**The deleted scoring page claimed it ran on Qwen — it never did.** It called the OpenAI API;
its only LLM dependency was the `openai` package. The Qwen naming was leftover from an early
prototype, and a real API key had been pasted into its README. That key belongs to a third party,
so nobody here can revoke it — see `docs/memory/leaked-key-not-ours-to-revoke.md` before treating
it as an open task. The whole folder was deleted on 2026-08-19. If you find Qwen references
outside archived research or historical discussion they are stale; the former DashScope-capable standalone pipeline was retired in A22.

---

## Repository Map (quick reference)

```
FamilyFinanceChat/
├── Dockerfile                    # Single line: FROM ghcr.io/open-webui/open-webui:v0.8.12
├── docker-compose.yml            # Full production stack (8 services)
├── prometheus.yml                # Prometheus scrape config
├── tools/kb_sync/                # CLI to manage OpenWebUI knowledge bases via REST API
├── monitoring/
│   ├── chat_metrics_filter.py    # Filter Function — install manually in OW admin UI
│   ├── exporter/                 # Health-probe sidecar (FastAPI)
│   └── README.md                 # Filter install instructions
├── grading_feature/
│   ├── backend/                  # FastAPI: chat extraction, scoring, ABI
│   └── frontend/                 # React/Vite dashboard
├── rag_bio_project/
│   ├── README.md                # A22 retirement notice
│   └── data_pdfs/                # Preserved FIN602 source PDFs
├── scripts/
│   ├── backfill_history.py       # One-time Prometheus history import utility
│   └── run_backfill.sh           # Wrapper for backfill (uses promtool)
├── docs/                         # PDF guides, setup notes, feature docs
├── legacy/                       # Vendor-fork tombstone and historical recovery reference
├── archive/                      # Stale files moved here during Spring 2026 cleanup
├── README.md                     # Project overview
├── SETUP.md                      # This is how you run it
├── HANDOFF.md                    # This document
└── ARCHITECTURE.md               # Technical deep-dive
```
