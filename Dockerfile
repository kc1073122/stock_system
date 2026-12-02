# Stage 1: Install frontend Node dependencies
FROM node:20-alpine AS frontend-deps
WORKDIR /fe
COPY web/frontend/package.json web/frontend/package-lock.json ./
RUN npm ci

# Stage 2: Build Next.js standalone frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /fe
COPY --from=frontend-deps /fe/node_modules ./node_modules
COPY web/frontend/ ./
ARG NEXT_PUBLIC_API_URL=/api
ARG INTERNAL_API_URL=http://127.0.0.1:8080
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL \
    INTERNAL_API_URL=$INTERNAL_API_URL \
    NEXT_TELEMETRY_DISABLED=1
RUN npm run build

# Stage 3: Provide Debian glibc-compatible Node binary for python:3.13-slim
FROM node:20-slim AS node-runtime

# Stage 4: All-in-one Python 3.13 + Node 20 runtime
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Taipei \
    NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0 \
    INTERNAL_API_URL=http://127.0.0.1:8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-client \
    curl \
    tzdata \
 && rm -rf /var/lib/apt/lists/*

COPY --from=node-runtime /usr/local/bin/node /usr/local/bin/node

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY core/ ./core/
COPY plugins/ ./plugins/
COPY plugins/ ./.plugins_seed/
COPY web/__init__.py web/server.py ./web/
COPY bot/ ./bot/
COPY mcp_server.py ./
COPY tests/ ./tests/

COPY --from=frontend-builder /fe/.next/standalone /app/frontend/
COPY --from=frontend-builder /fe/.next/static /app/frontend/.next/static

RUN mkdir -p /app/data /app/plugins/screeners /app/plugins/executions

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

EXPOSE 3000 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8080/api/health > /dev/null && curl -fsS http://127.0.0.1:3000/ > /dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
