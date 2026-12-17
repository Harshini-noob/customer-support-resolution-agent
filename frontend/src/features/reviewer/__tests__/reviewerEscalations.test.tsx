import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { PublicLayout } from "@/app/layouts/PublicLayout";
import { ReviewerLayout } from "@/app/layouts/ReviewerLayout";
import { AuthProvider } from "@/features/auth/AuthContext";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";
import { ReviewerDashboardPage } from "@/features/reviewer/ReviewerDashboardPage";
import { ReviewerEscalationDetailPage } from "@/features/reviewer/ReviewerEscalationDetailPage";
import { ReviewerEscalationsPage } from "@/features/reviewer/ReviewerEscalationsPage";
import { ReviewerQueuePage } from "@/features/reviewer/ReviewerQueuePage";
import type {
  AuthenticatedAccount,
  LoginResponse,
  ReviewerEscalationDetailResponse,
  ReviewerEscalationItem,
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

function makeCustomerAccount(): AuthenticatedAccount {
  return {
    account_id: 1,
    email: "cust@example.com",
    role: "customer",
    customer_id: 100,
    reviewer_id: null,
    reviewer_role: null,
    is_active: true,
  };
}

function makeEscalationItem(
  overrides: Partial<ReviewerEscalationItem> = {},
): ReviewerEscalationItem {
  return {
    escalation_id: "esc_1001",
    thread_id: "wf_thread_1001",
    workflow_reference: "WF-000101",
    customer_id: 100,
    escalation_category: "conflicting_evidence",
    escalation_reason: "Conflicting return window and final-sale clauses apply.",
    source_stage: "policy",
    status: "open",
    assigned_reviewer_id: null,
    created_at: "2026-12-15T10:00:00Z",
    updated_at: "2026-12-15T10:00:00Z",
    acknowledged_at: null,
    resolved_at: null,
    ...overrides,
  };
}

function makeEscalationDetail(
  overrides: Partial<ReviewerEscalationDetailResponse> = {},
): ReviewerEscalationDetailResponse {
  return {
    ...makeEscalationItem(overrides),
    policy_references: ["POL-RET-001", "POL-EXC-002"],
    resolution_notes: null,
    audit_events: [
      {
        event_id: "evt_1",
        event_type: "workflow_escalated",
        actor_type: "system",
        actor_id: null,
        created_at: "2026-12-15T10:00:00Z",
        metadata: { escalation_id: "esc_1001" },
      },
    ],
    ...overrides,
  };
}

async function signInAndNavigate(
  router: ReturnType<typeof createMemoryRouter>,
  account: AuthenticatedAccount,
  targetPath: string,
) {
  const user = userEvent.setup();
  await user.type(await screen.findByLabelText("Email address"), account.email);
  await user.type(screen.getByLabelText("Password"), "StrongPass!123");
  await user.click(screen.getByRole("button", { name: "Sign In" }));
  await waitFor(() => {
    expect(router.state.location.pathname).not.toBe("/login");
  });
  if (router.state.location.pathname !== targetPath) {
    await router.navigate(targetPath);
  }
}

function renderReviewerEscalationApp() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });

  const router = createMemoryRouter(
    [
      {
        element: <PublicLayout />,
        children: [{ path: "/login", element: <LoginPage /> }],
      },
      {
        path: "/customer",
        element: (
          <ProtectedRouteBoundary requiredRole="customer">
            <div>Customer Home</div>
          </ProtectedRouteBoundary>
        ),
      },
      {
        path: "/reviewer",
        element: (
          <ProtectedRouteBoundary requiredRole="reviewer">
            <ReviewerLayout />
          </ProtectedRouteBoundary>
        ),
        children: [
          { index: true, element: <ReviewerDashboardPage /> },
          { path: "queue", element: <ReviewerQueuePage /> },
          { path: "escalations", element: <ReviewerEscalationsPage /> },
          {
            path: "escalations/:escalationId",
            element: <ReviewerEscalationDetailPage />,
          },
          { path: "workflows/:threadId", element: <div>Workflow Detail</div> },
        ],
      },
    ],
    { initialEntries: ["/login"] },
  );

  render(
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <RouterProvider router={router} />
      </AuthProvider>
    </QueryClientProvider>,
  );

  return { router, queryClient };
}

describe("Reviewer Escalation Inbox UI", () => {
  beforeEach(() => {
    sessionStorage.clear();
    localStorage.clear();
    vi.restoreAllMocks();
  });

  it("renders Escalations nav entry, inbox list, filters, and pagination", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-reviewer",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-31T23:59:59Z",
      account,
    };

    const page1Items = Array.from({ length: 10 }, (_, idx) =>
      makeEscalationItem({
        escalation_id: `esc_${idx + 1}`,
        workflow_reference: `WF-00010${idx}`,
        status: idx === 0 ? "open" : "acknowledged",
        assigned_reviewer_id: idx === 0 ? null : "rev_sup_01",
      }),
    );
    const page2Items = [
      makeEscalationItem({
        escalation_id: "esc_11",
        workflow_reference: "WF-000111",
        escalation_category: "policy_unavailable",
      }),
    ];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/v1/auth/login")) {
        return jsonResponse(loginPayload);
      }
      if (url.includes("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.includes("/api/v1/reviewer/workflows")) {
        return jsonResponse({ workflows: [], limit: 50, offset: 0 });
      }
      if (url.includes("/api/v1/reviewer/escalations")) {
        const parsed = new URL(url, "http://localhost");
        const status = parsed.searchParams.get("status");
        const category = parsed.searchParams.get("category");
        const offset = Number(parsed.searchParams.get("offset") ?? "0");
        if (status === "open" || category === "policy_unavailable") {
          return jsonResponse({
            escalations: [page2Items[0]],
            limit: 10,
            offset: 0,
          });
        }
        return jsonResponse({
          escalations: offset === 10 ? page2Items : page1Items,
          limit: 10,
          offset,
        });
      }
      return jsonResponse({}, 404);
    });
    vi.stubGlobal("fetch", fetchMock);

    const { router } = renderReviewerEscalationApp();
    await signInAndNavigate(router, account, "/reviewer/escalations");

    expect(
      await screen.findByRole("link", { name: "Escalations" }),
    ).toBeInTheDocument();
    expect(await screen.findByText("esc_1")).toBeInTheDocument();
    expect(screen.getByText("WF-000100")).toBeInTheDocument();
    expect(screen.getAllByText("Conflicting Evidence").length).toBeGreaterThan(0);

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText("esc_11")).toBeInTheDocument();

    await user.selectOptions(
      screen.getByLabelText("Escalation Status"),
      "open",
    );
    await waitFor(() => {
      expect(
        fetchMock.mock.calls.some(([u]) => String(u).includes("status=open")),
      ).toBe(true);
    });

    await user.selectOptions(
      screen.getByLabelText("Category"),
      "policy_unavailable",
    );
    await waitFor(() => {
      expect(
        fetchMock.mock.calls.some(([u]) =>
          String(u).includes("category=policy_unavailable"),
        ),
      ).toBe(true);
    });
  });

  it("renders loading, error, and empty states in the escalation inbox", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-reviewer",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-31T23:59:59Z",
      account,
    };

    let mode: "error" | "empty" = "error";
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/v1/auth/login")) return jsonResponse(loginPayload);
        if (url.includes("/api/v1/auth/me")) {
          return new Headers(init?.headers).has("Authorization")
            ? jsonResponse(account)
            : jsonResponse({ detail: "Authentication required." }, 401);
        }
        if (url.includes("/api/v1/reviewer/workflows")) {
          return jsonResponse({ workflows: [], limit: 50, offset: 0 });
        }
        if (url.includes("/api/v1/reviewer/escalations")) {
          if (mode === "error") {
            return jsonResponse(
              { detail: "Escalation store temporarily unavailable." },
              503,
            );
          }
          return jsonResponse({ escalations: [], limit: 10, offset: 0 });
        }
        return jsonResponse({}, 404);
      }),
    );

    const { router } = renderReviewerEscalationApp();
    await signInAndNavigate(router, account, "/reviewer/escalations");
    expect(
      await screen.findByText("Unable to load escalation inbox"),
    ).toBeInTheDocument();

    mode = "empty";
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(
      await screen.findByText("No escalations match the selected filters."),
    ).toBeInTheDocument();
  });

  it("renders detail view and supports acknowledge, resolve with validation/confirmation, and dismiss", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-reviewer",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-31T23:59:59Z",
      account,
    };

    let current = makeEscalationDetail();
    const fetchMock = vi.fn(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/v1/auth/login")) return jsonResponse(loginPayload);
        if (url.includes("/api/v1/auth/me")) {
          return new Headers(init?.headers).has("Authorization")
            ? jsonResponse(account)
            : jsonResponse({ detail: "Authentication required." }, 401);
        }
        if (url.includes("/api/v1/reviewer/workflows")) {
          return jsonResponse({ workflows: [], limit: 50, offset: 0 });
        }
        if (url.includes("/api/v1/reviewer/escalations?")) {
          return jsonResponse({ escalations: [], limit: 5, offset: 0 });
        }
        if (url.endsWith("/api/v1/reviewer/escalations/esc_1001/acknowledge")) {
          current = {
            ...current,
            status: "acknowledged",
            assigned_reviewer_id: account.reviewer_id,
            acknowledged_at: "2026-12-15T10:05:00Z",
            audit_events: [
              ...current.audit_events,
              {
                event_id: "evt_2",
                event_type: "escalation_acknowledged",
                actor_type: "reviewer",
                actor_id: account.reviewer_id,
                created_at: "2026-12-15T10:05:00Z",
                metadata: {},
              },
            ],
          };
          return jsonResponse(current);
        }
        if (url.endsWith("/api/v1/reviewer/escalations/esc_1001/resolve")) {
          const parsedBody = JSON.parse(String(init?.body ?? "{}")) as {
            resolution_notes?: string;
          };
          current = {
            ...current,
            status: "resolved",
            assigned_reviewer_id: account.reviewer_id,
            resolved_at: "2026-12-15T10:10:00Z",
            resolution_notes: parsedBody.resolution_notes ?? null,
            audit_events: [
              ...current.audit_events,
              {
                event_id: "evt_3",
                event_type: "escalation_resolved",
                actor_type: "reviewer",
                actor_id: account.reviewer_id,
                created_at: "2026-12-15T10:10:00Z",
                metadata: {},
              },
            ],
          };
          return jsonResponse(current);
        }
        if (url.endsWith("/api/v1/reviewer/escalations/esc_1001")) {
          return jsonResponse(current);
        }
        return jsonResponse({}, 404);
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const { router } = renderReviewerEscalationApp();
    await signInAndNavigate(router, account, "/reviewer/escalations/esc_1001");

    expect(
      await screen.findByText(
        "Conflicting return window and final-sale clauses apply.",
      ),
    ).toBeInTheDocument();
    expect(screen.getByText("POL-RET-001")).toBeInTheDocument();
    expect(screen.getByText("Workflow Escalated")).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Acknowledge" }));

    expect(await screen.findByText("Escalation acknowledged.")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Acknowledge" }),
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Resolve" }));
    await user.click(screen.getByRole("button", { name: "Continue to Confirm" }));
    expect(
      screen.getByText("A resolution note is required."),
    ).toBeInTheDocument();

    await user.type(
      screen.getByLabelText("Resolution note (required)"),
      "Handled via manual outreach.",
    );
    await user.click(screen.getByRole("button", { name: "Continue to Confirm" }));
    await user.click(screen.getByRole("button", { name: "Confirm Resolution" }));

    expect(
      await screen.findByText("Escalation marked as resolved."),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Resolve" }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Dismiss" }),
    ).not.toBeInTheDocument();
  });

  it("validates dismiss reason, handles 409 mutation errors, and hides actions on terminal states", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-reviewer",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-31T23:59:59Z",
      account,
    };

    let current = makeEscalationDetail();
    let failNextDismiss = true;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/v1/auth/login")) return jsonResponse(loginPayload);
        if (url.includes("/api/v1/auth/me")) {
          return new Headers(init?.headers).has("Authorization")
            ? jsonResponse(account)
            : jsonResponse({ detail: "Authentication required." }, 401);
        }
        if (url.includes("/api/v1/reviewer/workflows")) {
          return jsonResponse({ workflows: [], limit: 50, offset: 0 });
        }
        if (url.includes("/api/v1/reviewer/escalations?")) {
          return jsonResponse({ escalations: [], limit: 5, offset: 0 });
        }
        if (url.endsWith("/api/v1/reviewer/escalations/esc_1001/dismiss")) {
          if (failNextDismiss) {
            failNextDismiss = false;
            return jsonResponse(
              { detail: "Escalation state conflicted with another update." },
              409,
            );
          }
          const parsedBody = JSON.parse(String(init?.body ?? "{}")) as {
            reason?: string;
          };
          current = {
            ...current,
            status: "dismissed",
            assigned_reviewer_id: account.reviewer_id,
            resolved_at: "2026-12-15T10:12:00Z",
            resolution_notes: parsedBody.reason ?? null,
          };
          return jsonResponse(current);
        }
        if (url.endsWith("/api/v1/reviewer/escalations/esc_1001")) {
          return jsonResponse(current);
        }
        return jsonResponse({}, 404);
      }),
    );

    const { router } = renderReviewerEscalationApp();
    await signInAndNavigate(router, account, "/reviewer/escalations/esc_1001");
    expect(await screen.findByRole("button", { name: "Dismiss" })).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Dismiss" }));
    await user.click(screen.getByRole("button", { name: "Continue to Confirm" }));
    expect(
      screen.getByText("A dismissal reason is required."),
    ).toBeInTheDocument();

    await user.type(
      screen.getByLabelText("Dismissal reason (required)"),
      "Duplicate escalation.",
    );
    await user.click(screen.getByRole("button", { name: "Continue to Confirm" }));
    await user.click(screen.getByRole("button", { name: "Confirm Dismissal" }));

    expect(
      await screen.findByText("Escalation action failed"),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Escalation state conflicted with another update."),
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Continue to Confirm" }));
    await user.click(screen.getByRole("button", { name: "Confirm Dismissal" }));
    expect(await screen.findByText("Escalation dismissed.")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Dismiss" }),
    ).not.toBeInTheDocument();
  });

  it("blocks customer-role access to /reviewer/escalations", async () => {
    const custAccount = makeCustomerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-customer",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-31T23:59:59Z",
      account: custAccount,
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/v1/auth/login")) return jsonResponse(loginPayload);
        if (url.includes("/api/v1/auth/me")) {
          return new Headers(init?.headers).has("Authorization")
            ? jsonResponse(custAccount)
            : jsonResponse({ detail: "Authentication required." }, 401);
        }
        return jsonResponse({}, 404);
      }),
    );

    const { router } = renderReviewerEscalationApp();
    await signInAndNavigate(router, custAccount, "/reviewer/escalations");
    expect(await screen.findByText("Customer Home")).toBeInTheDocument();
    expect(
      screen.queryByText("Escalation Inbox"),
    ).not.toBeInTheDocument();
  });

  it("renders separate Open Escalations section on Reviewer Dashboard without mixing approval metrics", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-reviewer",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-31T23:59:59Z",
      account,
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/v1/auth/login")) return jsonResponse(loginPayload);
        if (url.includes("/api/v1/auth/me")) {
          return new Headers(init?.headers).has("Authorization")
            ? jsonResponse(account)
            : jsonResponse({ detail: "Authentication required." }, 401);
        }
        if (url.includes("/api/v1/reviewer/workflows")) {
          return jsonResponse({ workflows: [], limit: 50, offset: 0 });
        }
        if (url.includes("/api/v1/reviewer/escalations")) {
          return jsonResponse({
            escalations: [makeEscalationItem()],
            limit: 5,
            offset: 0,
          });
        }
        return jsonResponse({}, 404);
      }),
    );

    const { router } = renderReviewerEscalationApp();
    await signInAndNavigate(router, account, "/reviewer");

    expect(await screen.findByText("Open Escalations")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Open Escalation Inbox" }),
    ).toBeInTheDocument();
    expect(await screen.findByText(/WF-000101/)).toBeInTheDocument();
    expect(screen.getByTestId("rev-stat-pending")).toHaveTextContent("0");
  });
});
