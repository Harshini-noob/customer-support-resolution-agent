import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { PublicLayout } from "@/app/layouts/PublicLayout";
import { ReviewerLayout } from "@/app/layouts/ReviewerLayout";
import { AuthProvider } from "@/features/auth/AuthContext";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";
import { ReviewerAuditPage } from "@/features/reviewer/ReviewerAuditPage";
import type {
  AuthenticatedAccount,
  LoginResponse,
  ReviewerAuditListResponse,
} from "@/types/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeReviewerAccount(): AuthenticatedAccount {
  return {
    account_id: 10,
    email: "supervisor@example.com",
    role: "reviewer",
    customer_id: null,
    reviewer_id: "rev_sup_01",
    reviewer_role: "support_supervisor",
    is_active: true,
  };
}

function renderAuditApp(queryClient?: QueryClient) {
  const client =
    queryClient ??
    new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

  const router = createMemoryRouter(
    [
      {
        element: <PublicLayout />,
        children: [{ path: "/login", element: <LoginPage /> }],
      },
      {
        path: "/reviewer",
        element: (
          <ProtectedRouteBoundary requiredRole="reviewer">
            <ReviewerLayout />
          </ProtectedRouteBoundary>
        ),
        children: [
          { index: true, element: <div>Reviewer Home</div> },
          { path: "queue", element: <div>Queue</div> },
          { path: "workflows/:threadId", element: <div>Workflow Detail</div> },
          { path: "workflows/:threadId/audit", element: <ReviewerAuditPage /> },
        ],
      },
    ],
    { initialEntries: ["/login"] },
  );

  render(
    <QueryClientProvider client={client}>
      <AuthProvider>
        <RouterProvider router={router} />
      </AuthProvider>
    </QueryClientProvider>,
  );

  return { router, queryClient: client };
}

describe("Reviewer Audit History UI", () => {
  it("renders chronological audit timeline, financial distinctions, filters, and strips sensitive metadata", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-rev-audit",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const auditPayload: ReviewerAuditListResponse = {
      thread_id: "thr_audit_1",
      events: [
        {
          event_id: "evt_1",
          event_type: "approval_requested",
          actor_type: "system",
          actor_id: "system_workflow",
          created_at: "2026-12-05T10:00:00Z",
          metadata: {
            resolution_type: "refund",
            amount_minor: 150000,
            proposal_fingerprint: "fp_should_be_hidden",
          },
        },
        {
          event_id: "evt_2",
          event_type: "approval_granted",
          actor_type: "reviewer",
          actor_id: "rev_sup_01",
          created_at: "2026-12-05T10:02:00Z",
          metadata: { comments: "Approved after inspection" },
        },
        {
          event_id: "evt_3",
          event_type: "execution_attempted",
          actor_type: "system",
          actor_id: "safe_execution",
          created_at: "2026-12-05T10:03:00Z",
          metadata: {
            idempotency_key: "idem_secret_hidden",
            execution_authorization: "auth_secret_hidden",
          },
        },
        {
          event_id: "evt_4",
          event_type: "execution_outcome",
          actor_type: "system",
          actor_id: "safe_execution",
          created_at: "2026-12-05T10:04:00Z",
          metadata: { verification_status: "pending", executed: true },
        },
        {
          event_id: "evt_5",
          event_type: "outcome_verified",
          actor_type: "system",
          actor_id: "verification_service",
          created_at: "2026-12-05T10:05:00Z",
          metadata: { status: "succeeded", confirmed: true },
        },
      ],
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_audit_1/audit")) {
        return jsonResponse(auditPayload, 200);
      }
      return jsonResponse({}, 404);
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const user = userEvent.setup();
    const { router } = renderAuditApp(queryClient);

    await user.type(screen.getByLabelText("Email address"), "supervisor@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/reviewer"));

    await router.navigate("/reviewer/workflows/thr_audit_1/audit");

    expect(await screen.findByText("Workflow Audit Trail")).toBeInTheDocument();
    const timeline = within(screen.getByRole("list", { name: "Audit history timeline" }));
    expect(timeline.getByText(/Approval Requested \(Proposed\)/)).toBeInTheDocument();
    expect(timeline.getByText(/Approval Granted/)).toBeInTheDocument();
    expect(timeline.getByText(/Execution Attempted/)).toBeInTheDocument();
    expect(timeline.getByText(/Execution Pending \/ Unknown/)).toBeInTheDocument();
    expect(timeline.getByText(/Verification Completed/)).toBeInTheDocument();

    // Sensitive metadata keys excluded
    expect(document.body.textContent).not.toContain("fp_should_be_hidden");
    expect(document.body.textContent).not.toContain("idem_secret_hidden");
    expect(document.body.textContent).not.toContain("auth_secret_hidden");

    // Chronological order toggle
    await user.selectOptions(screen.getByLabelText("Chronological Order"), "desc");
    const items = screen.getAllByRole("listitem");
    expect(items[0]?.textContent).toContain("Verification Completed");

    // Event type filter
    await user.selectOptions(screen.getByLabelText("Event Type"), "approval_granted");
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(timeline.getByText(/Approval Granted/)).toBeInTheDocument();

    // Logout clears reviewer audit cache
    await user.click(screen.getByRole("button", { name: "Sign Out" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(queryClient.getQueryCache().getAll()).toHaveLength(0);
  });

  it("handles empty, error/retry, 403, and 404 audit responses", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-rev-audit-err",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    let failEmptyOnce = true;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_empty/audit")) {
        if (failEmptyOnce) {
          failEmptyOnce = false;
          return jsonResponse({ detail: "Temporary error" }, 500);
        }
        return jsonResponse({ thread_id: "thr_empty", events: [] }, 200);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_403/audit")) {
        return jsonResponse({ detail: "Reviewer role required." }, 403);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_404/audit")) {
        return jsonResponse({ detail: "Not found" }, 404);
      }
      return jsonResponse({}, 404);
    });

    const user = userEvent.setup();
    const { router } = renderAuditApp();

    await user.type(screen.getByLabelText("Email address"), "supervisor@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/reviewer"));

    await router.navigate("/reviewer/workflows/thr_empty/audit");
    expect(await screen.findByText("Unable to load audit trail")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(
      await screen.findByText("No audit events recorded for this workflow."),
    ).toBeInTheDocument();

    await router.navigate("/reviewer/workflows/thr_403/audit");
    expect(await screen.findByText("Access denied")).toBeInTheDocument();

    await router.navigate("/reviewer/workflows/thr_404/audit");
    expect(await screen.findByText("Workflow not found")).toBeInTheDocument();
  });

  it("renders refund_reconciled events distinctly from execution and verification", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-rev-rec",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const auditPayload: ReviewerAuditListResponse = {
      thread_id: "thr_rec_1",
      events: [
        {
          event_id: "evt_ver",
          event_type: "outcome_verified",
          actor_type: "system",
          actor_id: "verification_service",
          created_at: "2026-12-05T10:05:00Z",
          metadata: { status: "succeeded" },
        },
        {
          event_id: "evt_rec",
          event_type: "refund_reconciled",
          actor_type: "system",
          actor_id: "refund_reconciliation_service",
          created_at: "2026-12-05T10:06:00Z",
          metadata: { status: "reconciled", amount_minor: 150000 },
        },
      ],
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_rec_1/audit")) {
        return jsonResponse(auditPayload, 200);
      }
      return jsonResponse({}, 404);
    });

    const user = userEvent.setup();
    const { router } = renderAuditApp();

    await user.type(screen.getByLabelText("Email address"), "supervisor@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/reviewer"));

    await router.navigate("/reviewer/workflows/thr_rec_1/audit");

    const recTimeline = within(
      await screen.findByRole("list", { name: "Audit history timeline" }),
    );
    expect(recTimeline.getByText(/Refund Reconciled/)).toBeInTheDocument();
    expect(recTimeline.getByText(/Refund Reconciliation/)).toBeInTheDocument();
    expect(
      screen.getByText(/Verification succeeded does not mean refund reconciliation succeeded/i),
    ).toBeInTheDocument();
  });
});
