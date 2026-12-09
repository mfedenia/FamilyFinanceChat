# Handoff Notes

To the next team working on FamilyFinanceChat:

This document is what we wish we had when we started. Read it before touching any code.

---

## What Was Built in Spring 2026

Fall 2026 work (live avatars, CI, reverse proxy, hosted grading, backups, alerting) is summarised in [README.md](README.md#what-we-built-in-fall-2026).

### OpenWebUI Upgrade and Decoupling (biggest accomplishment)

When we inherited the project it was locked to OpenWebUI v0.6.41 because our custom code replaced three of OpenWebUI's core internal files — ~6,500 lines of forked code that had to be manually re-merged with every upstream change. Upgrading was effectively impossible.

We decoupled the project completely. There is no custom Dockerfile; `docker-compose.yml` pulls a pinned upstream image. All customization happens through OpenWebUI's official plugin system (Filter Functions) and public REST API. The project can now track upstream OpenWebUI releases without any forking.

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

### Grading dashboard shows only `user` accounts
It extracts `EXTRACT_USER_ROLES=user`. On 2026-12-08, 45 student accounts (62 chats) were `pending`, presumably locked after the term, so the dashboard showed 2 students. Awaiting instructor confirmation; to include them, set `EXTRACT_USER_ROLES=user,pending` in `grading_feature/.env`.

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
We chose Caddy over Nginx because it obtains and renews Let's Encrypt certificates by itself. With Nginx we would need certbot, a renewal timer, and a reload hook, which is three more things to forget on a VM nobody watches. Caddy also proxies WebSockets with no extra configuration (Open WebUI streams chat replies over one), and it has bcrypt basic auth built in. On production that first reason did not hold: the campus-only GCP firewall stops Let's Encrypt reaching Caddy, so Caddy serves the certificate certbot already renews through Cloudflare DNS, and certbot must stay installed (`SETUP.md`, "Certificate on a firewalled VM"). The proxy is the only container published beyond localhost, and CI fails if another service in `docker-compose.yml` is published on all interfaces (`scripts/ci/compat_guards.sh`, check 6).

Open WebUI and Grafana keep their own logins and get no proxy auth: they have real user accounts, and a second basic-auth prompt in front of them would only add friction (and Grafana treats a basic-auth header as an API login). The grading dashboard has no accounts of its own, so the proxy supplies them. If the accounts file is missing, the dashboard fails closed with 401 and the rest of the site keeps working.

### File uploads directory
`docker-compose.yml` mounts `/mnt/gcs/fin602` as Open WebUI's uploads directory. It was meant to be a
GCS bucket mount, but the 2026-10-17 VM inspection found a plain local directory there. Treat
uploads as local VM data (covered by the A2 backups) until a bucket mount is set up and verified.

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

The README's [future-work section](README.md#what-we-would-work-on-next) is the current list. In
short:

- **Grading system and dashboard integration (biggest gap).** Avatar meetings already reach
  Open WebUI as chats, but the dashboard grades them like text. Next steps:
  - show spoken sessions alongside text sessions and filter and compare by modality;
  - add spoken-session metrics such as interruptions, talk-time ratio and hesitation;
  - grade how a student handles a couple;
  - check the rubric and ABI scores against instructor judgement and let instructors edit the
    rubric without code changes;
  - build instructor workflow features: student feedback views, gradebook export, and
    per-assignment and per-scenario views.
- **Avatar evaluation** with real students: latency, cost, and learning outcomes.
- **Keep the VM in line with the repository.** It matched `main` on 2026-12-08 (see
  `docs/memory/vm-state-differs-from-repo.md`); deploy only from `main` with `docker compose`, never by hand.

Items carried over from earlier handoffs that are still open:

1. **Replace basic auth with SSO** for the grading dashboard (`SETUP.md` §9).

2. **Decide whether to keep alerting (A20), then either drop it or build it out.** A20 added a GCP uptime check on `/ready` that emails a named person (`scripts/gcp_uptime_alert.sh`). It also added Grafana alert rules for Open WebUI memory and chat error rate (`monitoring/grafana/provisioning/alerting/`). The instructor has not confirmed this feature is wanted.
   - **To drop it:** delete the GCP uptime check (it lives in GCP, not the repo) and the two alerting provisioning files. Also remove the required `ALERT_EMAIL` and `SMTP_*` variables from `docker-compose.yml` and `SETUP.md`. Dashboards and metrics are unaffected.
   - **To build it out:** the biggest gap is the model provider. The chat error-rate alert is built on Open WebUI's HTTP metrics, but web-UI chats report model-provider failures (quota, bad key, outage) over the websocket after the HTTP request has already returned 200. So the most likely real failure, the OpenAI key running out, does not trip any alert. Closing that needs a different signal, e.g. a sidecar that sends a tiny chat completion every few minutes through the public API and exposes success/failure to Prometheus. Other options: alerts for the avatar service and grading container, and agreeing who receives alerts and when (e.g. during exam windows).

3. **Automate deployment.** CI now runs a smoke test and compatibility guards on every push, but deploying to the VM is still manual.

4. **Automate Filter Function installation.** The manual install-after-deploy step is fragile. Options: use the OpenWebUI REST API (`POST /api/v1/functions/`) to install it as part of a post-deploy script, or add it to a startup init container.

5. **Multi-tenant packaging.** The long-term goal is expanding to other courses and universities. Everything is currently single-tenant. Start with a docker-compose profile per course and think about data isolation for vector stores.

6. **Skills for financial frameworks.** OpenWebUI v0.8.0 added Skills — reusable instruction sets attachable to models, manageable from the UI. The course frameworks (ABI, financial planning rubrics) should live as Skills so a professor can update them without touching config files or asking a developer.

---

## Gotchas That Took Us a Long Time to Figure Out

**The vendor fork was the root of everything.** Every weird environment issue traced back to the fact that we were running a fork of OpenWebUI internals. Once we removed it, almost every mysterious startup and upgrade issue disappeared.

**Filter Functions share in-memory state between requests.** The `_state` dict in `chat_metrics_filter.py` was originally keyed by `user_id` and held synchronously. As part of task A9, it was ported to `async def` and keyed strictly by `(chat_id, message_id)` with automated stale-state pruning (requests without both IDs are rejected from timing state). Note: While in-memory state is isolated per message, Pushgateway still overwrites concurrent gauges across identical model labels within a scrape interval — full multi-user metric isolation requires counters/histograms or native OpenTelemetry export (A18).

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
├── docker-compose.yml            # Production stack (pinned images; Open WebUI v0.13.4)
├── prometheus.yml                # Prometheus scrape config
├── .github/workflows/            # CI: API smoke test, compatibility guards, gitleaks
├── avatar/                       # Live avatar service (GPT-Live + LiveAvatar); see avatar/README.md
├── proxy/                        # Caddy reverse proxy: TLS, routing, instructor login
├── tools/kb_sync/                # CLI to manage OpenWebUI knowledge bases via REST API
├── monitoring/
│   ├── chat_metrics_filter.py    # Filter Function — install manually in OW admin UI
│   ├── exporter/                 # Health-probe sidecar (FastAPI)
│   └── README.md                 # Filter install instructions
├── grading_feature/
│   ├── backend/                  # FastAPI: chat extraction, scoring, ABI
│   └── frontend/                 # React/Vite dashboard
├── rag_bio_project/
│   ├── README.md                 # A22 retirement notice
│   └── data_pdfs/                # Preserved FIN602 source PDFs
├── scripts/                      # Smoke test, backup, uptime alert, CI guards, benchmarks, backfill
├── tests/                        # Python unit tests
├── docs/                         # Guides, decisions, project memory (docs/memory/)
├── capstone_fall2026/            # Fall 2026 plan, compatibility policy, avatar track
├── legacy/                       # Vendor-fork tombstone and historical recovery reference
├── archive/                      # Stale files moved here during Spring 2026 cleanup
├── README.md                     # Project overview
├── SETUP.md                      # This is how you run it
├── HANDOFF.md                    # This document
└── ARCHITECTURE.md               # Technical deep-dive
```
