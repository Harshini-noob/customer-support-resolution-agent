import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "@/features/auth/AuthContext";
import { LoginPage } from "@/features/auth/LoginPage";
import { ReviewerEscalationDetailPage } from "@/features/reviewer/ReviewerEscalationDetailPage";
import { ReviewerEscalationsPage } from "@/features/reviewer/ReviewerEscalationsPage";
import { ReviewerQueuePage } from "@/features/reviewer/ReviewerQueuePage";
import { ReviewerWorkflowDetailPage } from "@/features/reviewer/ReviewerWorkflowDetailPage";
import {
  formatCompactId,
  getReviewerWorkflowIdentifier,
} from "@/features/reviewer/reviewerFormatters";
import type { AuthenticatedAccount, LoginResponse } from "@/types/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeReviewerAccount(): AuthenticatedAccount {
  return {
    account_id: 2,
    email: "reviewer@example.com",
    role: "reviewer",
    customer_id: null,
    reviewer_id: "rev_1",
    reviewer_role: "senior_reviewer",
    is_active: true,
  };
}

async function signInReviewer(
  router: ReturnType<typeof createMemoryRouter>,
) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const user = userEvent.setup();
  render(
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <RouterProvider router={router} />
      </AuthProvider>
    </QueryClientProvider>,
  );
  await user.type(screen.getByLabelText(/email/i), "reviewer@example.com");
  await user.type(screen.getByLabelText(/^password$/i), "ReviewerPass123!");
  await user.click(screen.getByRole("button", { name: /sign in/i }));
  return user;
}

describe("Reviewer workflow identifier formatting and table UX", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("formats friendly references, missing references, and compact internal IDs safely", () => {
    expect(formatCompactId("esc_1001", 14)).toBe("esc_1001");
    expect(formatCompactId("esc_9aae04a39d2f4d688116915830ff0a6a", 14)).toBe(
      "esc_9aae04a3…",
    );

    const withRef = getReviewerWorkflowIdentifier(
      "WF-000005",
      "f682880c8af04f81ab7573a94816ecea",
    );
    expect(withRef.primary).toBe("WF-000005");
    expect(withRef.isFriendly).toBe(true);
    expect(withRef.internalId).toBe("f682880c8af04f81ab7573a94816ecea");

    const withoutRef = getReviewerWorkflowIdentifier(
      null,
      "f28a0febcb194a22984d9156f2adb7d9",
    );
    expect(withoutRef.primary).toBe("Workflow Reference Unavailable");
    expect(withoutRef.isFriendly).toBe(false);
    expect(withoutRef.secondary).toBe("f28a0febcb19…");
    expect(withoutRef.internalId).toBe("f28a0febcb194a22984d9156f2adb7d9");
  });

  it("renders friendly references and graceful missing-reference fallback in Approval Queue while keeping UUID links and search", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "tok",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2099-01-01T00:00:00Z",
      account,
    };
    const oldUuid = "f682880c8af04f81ab7573a94816ecea";
    const newUuid = "f28a0febcb194a22984d9156f2adb7d9";

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.includes("/api/v1/reviewer/workflows")) {
        return jsonResponse({
          workflows: [
            {
              thread_id: oldUuid,
              workflow_reference: "WF-000005",
              approval_id: "apr_old",
              customer_id: 19,
              resolution_type: "refund",
              amount_minor: 150000,
              currency: "INR",
              risk_level: "medium",
              approval_status: "pending",
              requester_id: "customer:19",
              reviewer_id: null,
              created_at: "2026-12-08T10:00:00Z",
              updated_at: "2026-12-08T10:00:00Z",
            },
            {
              thread_id: newUuid,
              workflow_reference: null,
              approval_id: "apr_new",
              customer_id: 26,
              resolution_type: "refund",
              amount_minor: 150000,
              currency: "INR",
              risk_level: "low",
              approval_status: "pending",
              requester_id: "customer:26",
              reviewer_id: null,
              created_at: "2026-12-16T05:00:00Z",
              updated_at: "2026-12-16T05:00:00Z",
            },
          ],
          limit: 10,
          offset: 0,
        });
      }
      return jsonResponse({}, 404);
    });

    const router = createMemoryRouter(
      [
        { path: "/login", element: <LoginPage /> },
        { path: "/reviewer", element: <ReviewerQueuePage /> },
        { path: "/reviewer/queue", element: <ReviewerQueuePage /> },
      ],
      { initialEntries: ["/login"] },
    );

    const user = await signInReviewer(router);
    expect(await screen.findByText("WF-000005")).toBeInTheDocument();
    expect(screen.getByText("Workflow Reference Unavailable")).toBeInTheDocument();
    expect(screen.queryByText(oldUuid)).not.toBeInTheDocument();
    expect(screen.queryByText(newUuid)).not.toBeInTheDocument();

    const links = screen.getAllByRole("link", { name: /inspect/i });
    expect(links[0]).toHaveAttribute("href", "/reviewer/workflows/WF-000005");
    expect(links[1]).toHaveAttribute("href", `/reviewer/workflows/${newUuid}`);

    const searchInput = screen.getByLabelText(/search loaded page/i);
    await user.type(searchInput, "WF-000005");
    expect(screen.getByText("WF-000005")).toBeInTheDocument();
    expect(screen.queryByText("Workflow Reference Unavailable")).not.toBeInTheDocument();
  });

  it("renders friendly workflow reference, compact escalation ID, and truncated reason in Escalation Inbox", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "tok",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2099-01-01T00:00:00Z",
      account,
    };
    const escId = "esc_9aae04a39d2f4d688116915830ff0a6a";
    const wfUuid = "eebdef6c3d614bf790fe0ae41ee2401b";

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.includes("/api/v1/reviewer/escalations")) {
        return jsonResponse({
          escalations: [
            {
              escalation_id: escId,
              thread_id: wfUuid,
              workflow_reference: "WF-000028",
              customer_id: 19,
              escalation_category: "damaged_item",
              escalation_reason:
                "Customer reported damaged product on arrival requiring manual warehouse inspection.",
              source_stage: "resolution",
              status: "open",
              assigned_reviewer_id: null,
              created_at: "2026-12-14T05:45:52Z",
              updated_at: "2026-12-14T05:45:52Z",
              acknowledged_at: null,
              resolved_at: null,
            },
          ],
          limit: 10,
          offset: 0,
        });
      }
      return jsonResponse({}, 404);
    });

    const router = createMemoryRouter(
      [
        { path: "/login", element: <LoginPage /> },
        { path: "/reviewer", element: <ReviewerEscalationsPage /> },
      ],
      { initialEntries: ["/login"] },
    );

    await signInReviewer(router);
    expect(await screen.findByText("WF-000028")).toBeInTheDocument();
    expect(screen.getByText("esc_9aae04a3…")).toBeInTheDocument();
    expect(screen.queryByText(escId)).not.toBeInTheDocument();
    expect(screen.queryByText(wfUuid)).not.toBeInTheDocument();

    const inspectLink = screen.getByRole("link", { name: /inspect/i });
    expect(inspectLink).toHaveAttribute("href", `/reviewer/escalations/${escId}`);
  });

  it("renders compact escalation ID and friendly or pending workflow reference on Escalation Detail page", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "tok",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2099-01-01T00:00:00Z",
      account,
    };
    const escId = "esc_9aae04a39d2f4d688116915830ff0a6a";
    const wfUuid = "5d1f9fa9346640008116915830ff0a6a";

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith(`/api/v1/reviewer/escalations/${escId}`)) {
        return jsonResponse({
          escalation_id: escId,
          thread_id: wfUuid,
          workflow_reference: null,
          customer_id: 26,
          escalation_category: "undetermined_policy",
          escalation_reason: "Policy undetermined.",
          source_stage: "escalation",
          policy_references: [],
          status: "open",
          assigned_reviewer_id: null,
          resolution_notes: null,
          created_at: "2026-12-16T05:54:11Z",
          updated_at: "2026-12-16T05:54:11Z",
          acknowledged_at: null,
          resolved_at: null,
          audit_events: [],
        });
      }
      return jsonResponse({}, 404);
    });

    const router = createMemoryRouter(
      [
        { path: "/login", element: <LoginPage /> },
        {
          path: "/reviewer",
          element: <ReviewerEscalationDetailPage />,
        },
        {
          path: "/reviewer/escalations/:escalationId",
          element: <ReviewerEscalationDetailPage />,
        },
      ],
      { initialEntries: ["/login"] },
    );

    await signInReviewer(router);
    // Navigate via link or direct router push after sign-in
    await router.navigate(`/reviewer/escalations/${escId}`);
    expect(
      await screen.findByText("Escalation for Workflow Reference Unavailable"),
    ).toBeInTheDocument();
    expect(screen.getByText("esc_9aae04a3…")).toBeInTheDocument();
    expect(screen.getByText("5d1f9fa93466…")).toBeInTheDocument();
  });

  it("renders clear checkpoint-unavailable error on 409 for orphaned approval inspect", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "tok",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2099-01-01T00:00:00Z",
      account,
    };
    const orphanTid = "f28a0febcb1940f9a670b501891b13c6";

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith(`/api/v1/reviewer/workflows/${orphanTid}`)) {
        return jsonResponse(
          {
            detail: {
              code: "workflow_checkpoint_unavailable",
              workflow_reference: "WF-000042",
              message:
                "This workflow's approval record exists, but its execution checkpoint is missing. It cannot be inspected, approved, or executed.",
            },
          },
          409,
        );
      }
      return jsonResponse({}, 404);
    });

    const router = createMemoryRouter(
      [
        { path: "/login", element: <LoginPage /> },
        { path: "/reviewer", element: <ReviewerWorkflowDetailPage /> },
        { path: "/reviewer/workflows/:threadId", element: <ReviewerWorkflowDetailPage /> },
      ],
      { initialEntries: ["/login"] },
    );

    await signInReviewer(router);
    await router.navigate(`/reviewer/workflows/${orphanTid}`);
    expect(
      await screen.findByText("Workflow WF-000042 — Checkpoint Unavailable"),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "This workflow's approval record exists, but its execution checkpoint is missing. It cannot be inspected, approved, or executed.",
      ),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /back to queue/i })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /retry/i })).not.toBeInTheDocument();
    expect(document.body.textContent).not.toContain(orphanTid);
    expect(document.body.textContent).not.toContain("apr_");
  });
});
