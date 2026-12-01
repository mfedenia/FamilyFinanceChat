FROM node:22-bookworm-slim

WORKDIR /app

# Enable pnpm
RUN corepack enable

# Install workspace dependencies
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY server/package.json ./server/package.json
COPY web/package.json ./web/package.json

RUN pnpm install --frozen-lockfile

# Copy application source
COPY . .

# Build frontend for /practice/
RUN pnpm --dir web run build

ENV NODE_ENV=production
ENV PORT=8787

EXPOSE 8787

WORKDIR /app/server

CMD ["npm", "run", "start"]