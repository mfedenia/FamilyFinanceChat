# Production image for the FamilyFinanceChat Avatar service (frontend + Node orchestrator).
FROM node:22-alpine AS build

WORKDIR /app
RUN corepack enable

COPY package.json pnpm-workspace.yaml pnpm-lock.yaml ./
COPY server/package.json server/package.json
COPY web/package.json web/package.json

RUN pnpm install --frozen-lockfile

COPY shared ./shared
COPY server ./server
COPY web ./web
COPY scripts ./scripts

RUN pnpm --filter web build

FROM node:22-alpine AS runtime

WORKDIR /app
ENV NODE_ENV=production
ENV PORT=8787
ENV TRANSCRIPTS_DIR=/data/transcripts

RUN mkdir -p /data/transcripts && chown -R node:node /data /app

COPY --from=build --chown=node:node /app/package.json /app/pnpm-workspace.yaml ./
COPY --from=build --chown=node:node /app/node_modules ./node_modules
COPY --from=build --chown=node:node /app/shared ./shared
COPY --from=build --chown=node:node /app/server ./server
COPY --from=build --chown=node:node /app/web/dist ./web/dist

USER node
EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:8787/healthz').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["node", "server/node_modules/tsx/dist/cli.mjs", "server/src/index.ts"]
