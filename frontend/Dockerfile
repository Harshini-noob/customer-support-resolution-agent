# syntax=docker/dockerfile:1.7
# ResolveAI frontend: Vite build served by unprivileged Nginx, proxying /api and /health.

FROM node:22-alpine AS build
WORKDIR /src
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
# Same-origin API (nginx proxies /api) => no CORS and HttpOnly cookies just work.
ARG VITE_API_BASE_URL=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.27-alpine AS runtime
COPY nginx.conf /etc/nginx/templates/default.conf.template
COPY --from=build /src/dist /usr/share/nginx/html
# Rendered by the image's envsubst entrypoint; only these variables are substituted.
ENV BACKEND_UPSTREAM=backend:8000 \
    NGINX_ENVSUBST_FILTER="^BACKEND_UPSTREAM$"
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1:8080/nginx-health || exit 1
