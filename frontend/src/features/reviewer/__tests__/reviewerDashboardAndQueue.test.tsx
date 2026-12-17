import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { PublicLayout } from "@/app/layouts/PublicLayout";
import { ReviewerLayout } from "@/app/layouts/ReviewerLayout";
import { AuthProvider } from "@/features/auth/AuthContext";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";
import { ReviewerDashboardPage } from "@/features/reviewer/ReviewerDashboardPage";
import { ReviewerQueuePage } from "@/features/reviewer/ReviewerQueuePage";
import type {
  AuthenticatedAccount,
  LoginResponse,
  ReviewerWorkflowQueueItem,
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

function makeQueueItem(
  overrides: Partial<ReviewerWorkflowQueueItem> = {},
): ReviewerWorkflowQueueItem {
  return {
    thread_id: "thr_rev_1",
    approval_id: "apr_1",
    customer_id: 100,
    resolution_type: "refund",
    amount_minor: 250000,
    currency: "INR",
    risk_level: "high",
    approval_status: "pending",
    requester_id: "system_workflow",
    reviewer_id: null,
    created_at: "2026-12-05T10:00:00Z",
    updated_at: "2026-12-05T10:01:00Z",
    ...overrides,
  };
}

function renderReviewerApp(queryClient?: QueryClient) {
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
          { path: "workflows/:threadId", element: <div>Workflow Detail</div> },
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

describe("Reviewer Dashboard and Approval Queue", () => {
  it("renders dashboard with honest sample-scoped metrics and pending cases", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-rev-1",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const sampleRecords = [
      makeQueueItem({
        thread_id: "thr_hi_1",
        workflow_reference: "WF-000201",
        approval_id: "apr_hi_1",
        risk_level: "high",
        approval_status: "pending",
      }),
      makeQueueItem({
        thread_id: "thr_med_1",
        approval_id: "apr_med_1",
        risk_level: "medium",
        approval_status: "approved",
      }),
      makeQueueItem({
        thread_id: "thr_hi_2",
        approval_id: "apr_hi_2",
        risk_level: "high",
        approval_status: "rejected",
      }),
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.includes("/api/v1/reviewer/workflows") && url.includes("status=pending")) {
        return jsonResponse(
          { workflows: [sampleRecords[0]], limit: 5, offset: 0 },
          200,
        );
      }
      if (url.includes("/api/v1/reviewer/workflows")) {
        return jsonResponse({ workflows: sampleRecords, limit: 50, offset: 0 }, 200);
      }
      return jsonResponse({}, 404);
    });

    const user = userEvent.setup();
    const { router } = renderReviewerApp();

    await user.type(screen.getByLabelText("Email address"), "supervisor@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/reviewer"));

    expect(
      await screen.findByText(/not account-wide totals/i),
    ).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByTestId("rev-stat-pending")).toHaveTextContent("1");
    });
    expect(screen.getByTestId("rev-stat-high")).toHaveTextContent("2");
    expect(screen.getByTestId("rev-stat-medium")).toHaveTextContent("1");
    expect(screen.getByTestId("rev-stat-other")).toHaveTextContent("2");
    expect(screen.getByText(/WF-000201/)).toBeInTheDocument();
  });

  it("supports status/risk filters, pagination, and error/empty states on /reviewer/queue", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-rev-q",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const page1 = Array.from({ length: 10 }, (_, idx) =>
      makeQueueItem({
        thread_id: `thr_q1_${idx}`,
        approval_id: `apr_q1_${idx}`,
        risk_level: idx === 0 ? "high" : "medium",
      }),
    );

    let failOnce = false;
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.includes("/api/v1/reviewer/workflows")) {
        if (failOnce) {
          failOnce = false;
          return jsonResponse({ detail: "Database unavailable" }, 503);
        }
        if (url.includes("risk_level=high")) {
          return jsonResponse(
            {
              workflows: [makeQueueItem({ thread_id: "thr_high_only", approval_id: "apr_h" })],
              limit: 10,
              offset: 0,
            },
            200,
          );
        }
        if (url.includes("status=expired")) {
          return jsonResponse({ workflows: [], limit: 10, offset: 0 }, 200);
        }
        if (url.includes("offset=10")) {
          return jsonResponse(
            {
              workflows: [makeQueueItem({ thread_id: "thr_q2_0", approval_id: "apr_q2_0" })],
              limit: 10,
              offset: 10,
            },
            200,
          );
        }
        return jsonResponse({ workflows: page1, limit: 10, offset: 0 }, 200);
      }
      return jsonResponse({}, 404);
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const user = userEvent.setup();
    const { router } = renderReviewerApp(queryClient);

    await user.type(screen.getByLabelText("Email address"), "supervisor@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/reviewer"));

    await router.navigate("/reviewer/queue");
    expect(await screen.findByText("thr_q1_0")).toBeInTheDocument();

    // Pagination
    await user.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText("thr_q2_0")).toBeInTheDocument();

    // Risk filter resets to page 0 and passes risk_level=high
    await user.selectOptions(screen.getByLabelText("Risk Level"), "high");
    expect(await screen.findByText("thr_high_only")).toBeInTheDocument();
    expect(
      fetchSpy.mock.calls.some(([u]) => String(u).includes("risk_level=high")),
    ).toBe(true);

    // Status filter showing empty state
    await user.selectOptions(screen.getByLabelText("Risk Level"), "");
    await user.selectOptions(screen.getByLabelText("Approval Status"), "expired");
    expect(
      await screen.findByText("No workflows match the selected filters."),
    ).toBeInTheDocument();

    // Error + Retry state
    failOnce = true;
    await user.selectOptions(screen.getByLabelText("Approval Status"), "approved");
    expect(await screen.findByText("Unable to load approval queue")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("thr_q1_0")).toBeInTheDocument();

    // Logout clears reviewer query cache
    await user.click(screen.getByRole("button", { name: "Sign Out" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(queryClient.getQueryCache().getAll()).toHaveLength(0);
  });

  it("blocks customer accounts from accessing reviewer routes", async () => {
    const custAccount = makeCustomerAccount();
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ detail: "Authentication required." }, 401))
      .mockResolvedValueOnce(
        jsonResponse({
          access_token: "token-cust-block",
          token_type: "bearer",
          expires_in: 1800,
          expires_at: "2026-12-05T18:00:00Z",
          account: custAccount,
        }),
      )
      .mockResolvedValueOnce(jsonResponse(custAccount, 200));

    const user = userEvent.setup();
    const { router } = renderReviewerApp();

    await user.type(screen.getByLabelText("Email address"), "cust@example.com");
    await user.type(screen.getByLabelText("Password"), "CustPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/customer"));

    await router.navigate("/reviewer/queue");
    expect(await screen.findByText("Access denied (403)")).toBeInTheDocument();
  });
});
