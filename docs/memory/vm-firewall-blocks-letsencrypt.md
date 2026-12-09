---
name: vm-firewall-blocks-letsencrypt
description: qasap-vm01's university firewall admits only campus/IAP addresses on 80/443, so Caddy's own Let's Encrypt challenge times out; Caddy serves certbot's Cloudflare-DNS certificate instead.
metadata:
  type: project
---

Found on 2026-12-08, the first time the A16 Caddy proxy ran in production. Caddy's certificate
request failed with `Timeout during connect (likely firewall problem)` for `case.fedenia.us`
(`34.21.82.118`, the VM's own IP).

- The only GCP rule admitting ports 80/443 is `uw-default-firewall-wsb-hc-qasap`. Its sources are
  UW–Madison ranges (`128.104/16`, `128.105/16`, `144.92/16`, `72.33/16`, `146.151/16` halves,
  `198.133.224/24`, `198.133.225/24`, `198.51.254/24`) plus IAP (`35.235.240.0/20`). The name
  suggests the university manages it; the team has only viewer rights on the project.
- The pre-existing host nginx was never affected: its certbot certificate uses
  `authenticator = dns-cloudflare` (Cloudflare DNS challenge), which needs no inbound connection.
  That certificate was valid until 2027-02-17 when checked.
- Fix: Caddy loads certbot's files through the gitignored `proxy/tls_files.caddy` and the
  read-only `/etc/letsencrypt` mount; a certbot deploy hook restarts the proxy after renewal.
  Steps: `SETUP.md`, "Certificate on a firewalled VM".

**Why:** local testing never exercises this (`PUBLIC_HOSTNAME=localhost` gets a self-signed
certificate), and the A16 rationale in `HANDOFF.md` assumed Let's Encrypt could reach the VM.

**How to apply:** keep certbot's renewal timer and the deploy hook in place on the VM; do not
retire certbot along with nginx. Any new public service on this VM is reachable only from campus
or the VPN. Related: [[vm-state-differs-from-repo]].
