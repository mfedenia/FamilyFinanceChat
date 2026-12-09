#!/bin/sh
# certbot deploy hook: restart the reverse proxy so Caddy loads a renewed certificate.
#
# Only needed where Caddy serves certbot's certificate (proxy/tls_files.caddy). Caddy does not
# watch certificate files, so without this it keeps serving the old certificate until it expires.
# certbot runs deploy hooks only after a successful renewal, as root.
#
# Install on the VM:
#   sudo install -m 755 scripts/certbot-deploy-restart-proxy.sh \
#       /etc/letsencrypt/renewal-hooks/deploy/restart-proxy.sh
set -eu
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
if docker inspect proxy >/dev/null 2>&1; then
  docker restart proxy >/dev/null
  logger -t certbot-deploy "restarted proxy for renewed certificate: ${RENEWED_DOMAINS:-unknown}"
fi
