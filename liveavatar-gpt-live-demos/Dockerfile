# The couple avatar app as a container: the `avatar-app` compose service at
# https://<PUBLIC_HOSTNAME>/practice/ (repo docker-compose.yml, profile "avatar").
#
# Open WebUI extension surface: A8 sidecar container. Nothing in Open WebUI is
# changed; this app reaches it only through its public REST API.
#
# Build arg VITE_BASE is the path Caddy serves the app under (it strips the
# prefix before proxying, so the server itself still sees /api, /ws, ...).
#
# All configuration is environment (the compose service sets it); no .env is
# copied into the image.

FROM node:20.19.5-alpine3.22 AS build
WORKDIR /app
RUN corepack enable
# Dependencies first, so source edits do not reinstall them.
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY server/package.json server/
COPY web/package.json web/
RUN pnpm install --frozen-lockfile
COPY shared shared
COPY server server
COPY web web
ARG VITE_BASE=/practice/
RUN VITE_BASE="$VITE_BASE" pnpm --filter web build \
 && pnpm --filter server typecheck

FROM node:20.19.5-alpine3.22
WORKDIR /app
ENV NODE_ENV=production \
    PORT=8787 \
    TRANSCRIPTS_DIR=/data/transcripts
# pnpm's layout: the store in /app/node_modules/.pnpm, per-package links in
# server/node_modules. Both are copied so the relative links still resolve.
COPY --from=build /app/package.json /app/pnpm-workspace.yaml ./
COPY --from=build /app/node_modules node_modules
COPY --from=build /app/shared shared
COPY --from=build /app/server server
COPY --from=build /app/web/dist web/dist
RUN mkdir -p /data/transcripts && chown -R node:node /data
USER node
# 8787: the app (routed by Caddy). 9464: Prometheus metrics (internal only, never routed).
EXPOSE 8787 9464
WORKDIR /app/server
# tsx is how `pnpm start` runs the server too; it resolves from server/node_modules.
CMD ["node", "--import", "tsx", "src/index.ts"]
