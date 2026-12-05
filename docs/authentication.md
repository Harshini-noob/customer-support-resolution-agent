# ResolveAI Authentication Foundation

## Overview

ResolveAI uses database-backed authentication (`user_accounts` table) with Argon2id password hashing and short-lived HMAC-SHA256 (`HS256`) JWT bearer tokens.

Authentication establishes a verified server-side `AuthenticatedPrincipal` and constructs `TrustedCustomerContext` or `TrustedReviewerContext` strictly from server-verified database records and validated tokens—never from request bodies, query parameters, or LLM outputs.

## Environment Variables

Configure these in `.env` (see `.env.example`):

| Variable | Default | Description |
| --- | --- | --- |
| `AUTH_JWT_SECRET` | `None` (required at runtime) | Signing secret for JWT access tokens. Must be set to a strong random value (32+ bytes). Never commit real secrets. |
| `AUTH_JWT_ALGORITHM` | `HS256` | Allowed HMAC signing algorithm (`HS256`, `HS384`, `HS512`). |
| `AUTH_JWT_ISSUER` | `resolveai` | Expected `iss` claim validated on every token decode. |
| `AUTH_JWT_AUDIENCE` | `resolveai-api` | Expected `aud` claim validated on every token decode. |
| `AUTH_ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Access token lifetime in minutes. |
| `AUTH_PASSWORD_MIN_LENGTH` | `8` | Minimum password length enforced during account provisioning. |
| `AUTH_PASSWORD_MAX_LENGTH` | `128` | Maximum password length enforced before Argon2id hashing/verification. |

## Password Hashing

- Library: `pwdlib[argon2]` (`argon2-cffi` backend, Argon2id).
- Constant-time verification is performed by `pwdlib`.
- Unknown accounts execute a dummy Argon2id verification to reduce timing differences.
- Plaintext passwords and password hashes are never logged.

## Token Design & Validation

Issued JWTs include:
- `sub`: stringified `user_accounts.id`
- `role`: `customer` or `reviewer`
- `token_type`: `access`
- `iss`, `aud`, `iat`, `exp`, `jti`

No customer PII (such as email or name) is placed in JWT claims.

On every authenticated request, `AuthService.authenticate_bearer_token()` verifies the signature, expiration, issuer, audience, `token_type == "access"`, and reloads the `UserAccount` from PostgreSQL to verify `is_active` and role consistency.

## Endpoints

- `POST /api/v1/auth/login`: Validates `{ "email", "password" }` (`extra="forbid"`), returns bearer `access_token`, `token_type`, `expires_in`, `expires_at`, and minimal `account` metadata. Returns generic `401` on invalid credentials or disabled accounts.
- `GET /api/v1/auth/me`: Requires `Authorization: Bearer <token>`, returns the server-verified `AuthenticatedAccountResponse`.

## Account Provisioning

No hardcoded default passwords are shipped or seeded, and no public registration endpoint is exposed. Provision accounts explicitly via `scripts/provision_account.py`:

```bash
python scripts/provision_account.py customer --email aarav.sharma@resolveai-demo.in --customer-id 19
python scripts/provision_account.py reviewer --email reviewer.integration@resolveai-demo.in --reviewer-id rev_integration_01
```

Passwords are read interactively via `getpass` (or `--password-stdin` for automation) and hashed with Argon2id via `AuthService`.

## Local Development Setup

1. Generate a signing secret and set `AUTH_JWT_SECRET` in `.env`.
2. Apply the database migration (`alembic upgrade head`, revision `c4a9e2d1f7b3`).
3. Provision local test accounts via `AuthService`.

## Security Limitations

- **No token revocation list / refresh tokens yet:** Access tokens are short-lived (`30` minutes default); disabling `user_accounts.is_active` immediately invalidates existing tokens because `authenticate_bearer_token()` checks the database on every request, though per-token revocation (`jti` denylist) and refresh tokens are not yet implemented.
- **No rate limiting / lockout:** Brute-force protection at the login endpoint should be enforced at the API gateway/reverse proxy or added as middleware before public deployment.
- **Workflow endpoints not yet mounted:** Customer and reviewer workflow routes are deferred to subsequent tasks.
