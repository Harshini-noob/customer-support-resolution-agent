# ResolveAI Investigation Tools (T5.1 / T5.1.1)

## 1. Overview

The `app/tools/` module provides a controlled, read-only tool layer that exposes ResolveAI's existing T3 customer and order investigation services through validated Pydantic contracts and a deterministic registry.

> **Important Scope Note:** These tools are **internal application capabilities** only. They are not yet exposed to an autonomous LLM agent, LangGraph workflow, or public HTTP endpoint.

## 2. Architecture

The tool layer is intentionally isolated from:
- API routes (`app/api/`)
- Database repositories (`app/repositories/`)
- Business services (`app/services/`)
- Future LLM agent implementations (`app/agents/`, `app/workflows/`)

Module structure:
- `app/tools/context.py` — `TrustedCustomerContext` frozen dataclass and `create_trusted_customer_context()` server-side factory, isolated from Pydantic tool schemas.
- `app/tools/schemas.py` — Pydantic v2 input/output schemas, `ToolResult`, `ToolStatus`, and `ToolError`.
- `app/tools/registry.py` — Deterministic `ToolRegistry` and `ToolDefinition` for exact-name lookup, schema exposure, argument validation, context enforcement, and controlled invocation.
- `app/tools/investigation_tools.py` — `InvestigationToolset` delegating directly to `InvestigationService` and `TicketLifecycleService`, plus `create_investigation_tool_registry` and `get_investigation_tool_registry`.
- `app/tools/__init__.py` — Public exports for the tool package.

All database access reuses the application's injected SQLAlchemy `Session` via `RepositoryBundle` (`create_repository_bundle(session)` or `Depends(get_repository_bundle)`). Tools never create independent database sessions.

## 3. Available Read-Only Tools

| Tool Name | Description | Backing T3 Service |
| --- | --- | --- |
| `get_customer_profile` | Minimal non-sensitive customer profile (`customer_id`, `name`, `created_at`) | `InvestigationService.get_customer_order_history` |
| `get_customer_orders` | Bounded, paginated list of customer orders (`limit` 1–100, `offset` >= 0) | `InvestigationService.get_customer_order_history` |
| `get_order_details` | Customer-owned order details, items, payments, returns, delivery info, and related tickets | `InvestigationService.investigate_order` |
| `investigate_customer` | Structured customer investigation combining profile, recent orders, ticket history, and optional order-level payments/returns | `InvestigationService` & `TicketLifecycleService` |

## 4. Input & Output Contracts & Data Minimization

Every tool accepts a strict Pydantic v2 input schema (`extra="forbid"`, boolean values rejected for integer IDs, no authentication context fields) and returns a `ToolResult[OutputT]` envelope:

- `tool_name`: Exact registered tool name.
- `status`: `success`, `not_found`, `invalid_input`, `access_denied`, or `internal_error`.
- `data`: Typed output model (`CustomerProfileOutput`, `CustomerOrdersOutput`, `OrderDetailsOutput`, or `InvestigateCustomerOutput`) when `status == "success"`.
- `error`: `ToolError(code, message)` when `status != "success"`.

**Data Minimization:** `CustomerProfileOutput` intentionally excludes `email` and other unnecessary PII, returning only `customer_id`, `name`, and `created_at`. Tool results never include authentication metadata (`auth_source`, `is_authenticated`).

## 5. Security Boundaries & Trust Model

### Trusted Customer Context Construction
- `TrustedCustomerContext` is a frozen dataclass (not a Pydantic model) stored in `app/tools/context.py`, separate from all tool input schemas.
- `_is_authenticated` defaults to `False` and `is_authenticated` is a read-only property that requires both `_is_authenticated is True` and the module-private `_TRUSTED_CONTEXT_TOKEN` issued only by `create_trusted_customer_context(customer_id, *, auth_source, authenticated)`.
- `create_trusted_customer_context` has no `True` default for `authenticated`.
- **Trust Boundary & Limitation:** Python object construction is not cryptographically unforgeable. Security relies on ensuring that **only** trusted server-side authentication/dependency code calls `create_trusted_customer_context()` and passes it to `ToolRegistry.invoke()`, and that neither LLM tool arguments nor customer-facing API request bodies can construct or override `TrustedCustomerContext`.

### Secure Registry Defaults
- `ToolRegistry`, `create_investigation_tool_registry`, and the FastAPI dependency `get_investigation_tool_registry` all enforce `require_trusted_context=True` by default.
- `get_investigation_tool_registry` does not expose any parameter to disable context enforcement.
- Context-free execution (`require_trusted_context=False`) is an explicit opt-in intended solely for isolated unit tests or trusted internal jobs.
- Missing, unauthenticated, forged, or mismatched `TrustedCustomerContext` instances are rejected with `ToolStatus.ACCESS_DENIED`.

### Known Authentication Limitation
ResolveAI **does not yet have an authentication middleware or identity provider**. Until an authentication layer is implemented, `create_trusted_customer_context` defines the server-side boundary contract that future authentication middleware must call after verifying a user's session or token.

## 6. Example Tool Invocation

```python
from app.services import create_repository_bundle
from app.tools import (
    create_investigation_tool_registry,
    create_trusted_customer_context,
)

repositories = create_repository_bundle(db_session)
registry = create_investigation_tool_registry(repositories)  # require_trusted_context=True by default

context = create_trusted_customer_context(
    42,
    auth_source="verified_session",
    authenticated=True,
)
result = registry.invoke(
    "investigate_customer",
    {"customer_id": 42, "order_id": 1001},
    context=context,
)

payload = result.model_dump(mode="json")
```
