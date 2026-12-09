---
name: vm-state-differs-from-repo
description: Since 2026-12-08 the production VM (qasap-vm01) runs exactly main's docker-compose.yml; what is still VM-only, and the drift found before then. Re-check with the Phase 6 commands before trusting it.
metadata:
  type: project
---

**Resolved 2026-12-08.** The deployed checkout (`/opt/openwebui/FamilyFinanceChat`) was brought
to `main` at `42fb7c2` and started with `docker compose up -d --remove-orphans`. Verified: clean
`git status`, `docker compose up --dry-run` changes nothing, running images equal
`docker compose config --images`. Backup taken first: `/opt/backup/2026-12-08_184454`, plus
Grafana/Prometheus volume tarballs in `/opt/backup/volumes-2026-12-08`.

**Still VM-only, by design or pending:**
- Gitignored config: `.env`, `grading_feature/.env`, `proxy/grading_users.caddy`,
  `proxy/tls_files.caddy` (see [[vm-firewall-blocks-letsencrypt]]).
- certbot (snap) and its deploy hook stay; host nginx is stopped and disabled.
- Alert email is off: `SMTP_*` hold placeholders.
- `OPENWEBUI_API_KEY` (root and grading `.env`) is an `sk-` key on jjli8's admin account. The
  previous value was an expired browser session token (`eyJ…`) that nothing had used until the
  avatar; grading's `OPENWEBUI_BEARER_TOKEN` (also expired, and preferred over the key) is
  commented out.
- 45 student accounts are `pending` (62 chats) and hidden from the grading dashboard; awaiting
  instructor confirmation (`HANDOFF.md`).
- Not ours, left running: the Interactive Brokers / trading containers.
- Left for a decision: staging data in `/home/mdhanif_wisc_edu/ffc-staging/`; checkout leftovers
  and the old `webui.db.bak*` copies moved to `/opt/backup/vm-leftovers-2026-12-08/` (root-only);
  `ffc-rollback/*` images (~10 GB) can be removed after a week.

**Drift found before (2026-10-17 to 2026-12-08):** checkout 93 commits behind and pinning
Open WebUI 0.11.4 while 0.13.4 ran; Grafana 9.0.0, Prometheus 2.51.2; no proxy (host nginx);
a staging stack bind-mounting forked Open WebUI files (policy F1); `webui.db` and backup copies
world-readable; `.env` owned by a former student's account.

**Why:** the repo describes the intended state; the VM drifted from it for months unnoticed.

**How to apply:** change production only through `main` and `docker compose`. Before any VM
operation, still run `sudo docker ps` and `sudo docker compose up -d --dry-run` to confirm
nothing drifted. git there needs `-c safe.directory=/opt/openwebui/FamilyFinanceChat`. Backup
procedure: [`docs/backup/backup-restore.md`](../backup/backup-restore.md). Related:
[[secrets-never-in-repo]].
