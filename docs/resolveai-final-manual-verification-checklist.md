# ResolveAI v1.0 — Final Manual Verification Checklist

**Note on Scope:** Automated tests (`458` backend tests, `44` frontend tests, `tsc`, `vite build`, and unified evaluation baseline checks) have already passed. This checklist is for **manual browser and operational verification** by the developer prior to v1.0 sign-off.

---

## 1. Prerequisites & Startup Commands

### Required Services
- Docker Desktop running (`resolveai-postgres` healthy on `127.0.0.1:5432`).
- Local Ollama running (`http://127.0.0.1:11434`) with `qwen2.5:3b` and `nomic-embed-text` (or configured Groq API key in `.env` if testing Groq).
- `.env` configured locally (never commit or share `.env`).

### Startup Commands
1. **Verify infrastructure & migrations:**
   ```powershell
   docker compose up -d db
   .\venv\Scripts\python.exe -m alembic current
   ```
   Expected Alembic head: `a7c4e9b1d2f6 (head)`.
2. **Start FastAPI Backend (single worker due to SQLite checkpointer):**
   ```powershell
   .\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
   ```
3. **Start React/Vite Frontend (new terminal):**
   ```powershell
   Set-Location frontend
   npm run dev
   ```

### URLs
- **Frontend:** `http://127.0.0.1:5173`
- **Backend Health:** `http://127.0.0.1:8001/health` (and `/health/ready`)
- **API Docs (Swagger):** `http://127.0.0.1:8001/docs`
- **Prometheus / Grafana (if `--profile monitoring` enabled):** `http://127.0.0.1:9090` / `http://127.0.0.1:3000`

### Test Accounts
- Use your locally provisioned customer and reviewer test accounts in `.env` / local seed script (`scripts/seed.py`). Do **not** hardcode or commit passwords/tokens.

---

## 2. Manual Customer Workflow Checks
1. **Login & Dashboard:** Open `http://127.0.0.1:5173/login`, sign in as a **customer**, verify `/customer` dashboard and `/customer/orders` load without console/network errors.
2. **Order Status Inquiry (`NO_ACTION`):** Submit `"What is the delivery status of my order #<id>?"` for an owned delivered order.
   - *Expected:* Completes quickly with verified order facts, `no_action` resolution, and zero refund/approval created.
3. **Ambiguous Refund/Replacement (`NEEDS_INFORMATION` + Resume):** Submit `"I am not sure whether I want a refund or replacement for order #<id>."`
   - *Expected:* Workflow pauses in `needs_information`; submit follow-up clarification in the UI and verify it resumes cleanly.
4. **Eligible Refund Proposal:** Submit a refund request with selected item(s) on an eligible delivered order.
   - *Expected:* Workflow reaches `awaiting_approval` with deterministic refund calculation (`WF-XXXXXX` reference shown).
5. **Damaged-Item Escalation:** Submit `"My order #<id> arrived damaged"` for an owned order.
   - *Expected:* Workflow reaches `escalated` without auto-approving or executing any refund.

---

## 3. Manual Reviewer Workflow Checks
1. **Role Isolation:** Sign out of customer account and sign in as a **reviewer**.
2. **Approval Queue (`/reviewer/queue`):** Open a pending `awaiting_approval` workflow, inspect evidence/citations/risk, and approve (or reject with reason).
   - *Expected:* Mock execution & verification states update cleanly; audit timeline distinguishes approval, execution, verification, and reconciliation.
3. **Escalation Inbox (`/reviewer/escalations`):** Locate open escalation cases (including the damaged-item test above), open detail view, test **Acknowledge** -> **Resolve** (or **Dismiss**) with required notes.
   - *Expected:* Status transitions persist and appear in audit history.

---

## 4. Manual Security & Responsive Checks
1. **RBAC Enforcement:** While signed in as a **customer**, navigate directly to `/reviewer/queue` and `/reviewer/escalations`.
   - *Expected:* Blocked / workspace-restricted view; reviewer APIs return `403`.
2. **Responsive Viewports:** Inspect `/customer/requests`, `/reviewer/queue`, and `/reviewer/escalations` at `1440×900`, `768×1024`, and `390×844`.
   - *Expected:* No page-level horizontal overflow; table scrolling stays inside table wrappers.

---

## 5. Read-Only Database Verification
Run a read-only check against PostgreSQL to confirm persisted records:
```sql
SELECT current_database(), count(*) FROM escalation_cases;
SELECT event_type, count(*) FROM audit_events GROUP BY event_type ORDER BY count(*) DESC;
```

---

## 6. Known Limitations & Sign-Off
- **Known Limitations:** Single backend worker required (`AsyncSqliteSaver`), mocked payment/shipping gateways, `DEBUG=false` required for non-dev deployment, and single-origin proxy or `CORSMiddleware` needed for cross-origin serving.
- **Developer Sign-Off:** `[ ] Passed manual verification for ResolveAI v1.0 (controlled deployment)` — Date: `__________` Reviewer: `__________`
