# ResolveAI Frontend

React 19 + TypeScript (strict) + Vite frontend for the ResolveAI Customer Support Resolution platform.

## Prerequisites

- Node.js 22+ and npm 10+
- ResolveAI FastAPI backend running on `http://127.0.0.1:8001`

## Development

```bash
cd frontend
npm install
npm run dev
```

The Vite dev server runs at `http://localhost:5173` and proxies all `/api` requests to `http://127.0.0.1:8001`.

## Scripts

- `npm run dev` — Start the Vite development server with `/api` proxy.
- `npm run typecheck` — Run strict TypeScript checking (`tsc --noEmit`).
- `npm run build` — Run TypeScript checking and build the production bundle (`dist/`).
- `npm run preview` — Preview the built production bundle locally.

## Structure

- `src/app/` — Application shell, TanStack Query provider, router, and route layouts (`PublicLayout`, `CustomerLayout`, `ReviewerLayout`).
- `src/components/` — Reusable accessible UI primitives (`Button`, `Input`, `Card`, `Badge`, `LoadingState`, `ErrorState`).
- `src/features/auth/` — Login placeholder and `ProtectedRouteBoundary`.
- `src/features/customer/` — Customer Portal route views.
- `src/features/reviewer/` — Reviewer Operations route views.
- `src/lib/` — Typed `ApiClient` with `X-Correlation-ID` propagation and normalized `ApiClientError`.
- `src/styles/` — CSS Custom Properties (`tokens.css` with light/dark theme variables) and `global.css`.
- `src/types/` — Shared TypeScript API contracts.
