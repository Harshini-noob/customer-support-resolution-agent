import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { CustomerLayout } from "@/app/layouts/CustomerLayout";
import { ReviewerLayout } from "@/app/layouts/ReviewerLayout";
import { AuthProvider } from "@/features/auth/AuthContext";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";
import { CustomerDashboardPage } from "@/features/customer/CustomerDashboardPage";
import { CustomerRequestDetailPage } from "@/features/customer/CustomerRequestDetailPage";
import { CustomerRequestsPage } from "@/features/customer/CustomerRequestsPage";
import { formatWorkflowReference } from "@/features/customer/customerFormatters";
import { ReviewerAuditPage } from "@/features/reviewer/ReviewerAuditPage";
import { ReviewerQueuePage } from "@/features/reviewer/ReviewerQueuePage";
import { ReviewerWorkflowDetailPage } from "@/features/reviewer/ReviewerWorkflowDetailPage";
import type { AuthenticatedAccount, LoginResponse } from "@/types/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Workflow Reference Display", () => {
  it("formats workflow_reference safely with fallbacks when missing", () => {
    expect(
      formatWorkflowReference("WF-000005", "f682880c8af04f81ab7573a94816ecea"),
    ).toBe("WF-000005");
    expect(
      formatWorkflowReference(null, "f682880c8af04f81ab7573a94816ecea", "Request #", 8),
    ).toBe("Workflow Reference Unavailable");
    expect(formatWorkflowReference(undefined, undefined)).toBe(
      "Workflow Reference Unavailable",
    );
  });

  it("displays WF-000005 instead of UUID in customer views while keeping UUID routing", async () => {
    const uuid = "f682880c8af04f81ab7573a94816ecea";
    const account: AuthenticatedAccount = {
      account_id: 1,
      email: "customer@example.com",
      role: "customer",
      customer_id: 19,
      reviewer_id: null,
      reviewer_role: null,
      is_active: true,
    };
    const loginPayload: LoginResponse = {
      access_token: "tok",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2099-01-01T00:00:00Z",
      account,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith("/api/v1/customer/profile")) {
        return jsonResponse({
          customer_id: 19,
          name: "Aarav Sharma",
          email: "customer@example.com",
          created_at: "2026-11-01T10:00:00Z",
        });
      }
      if (url.includes("/api/v1/customer/orders")) {
        return jsonResponse({ orders: [], limit: 5, offset: 0 });
      }
      if (url.endsWith(`/api/v1/customer/workflows/${uuid}`)) {
        return jsonResponse({
          thread_id: uuid,
          workflow_reference: "WF-000005",
          current_stage: "completed",
          workflow_status: "completed",
          resumed: false,
          needs_information: false,
          started_at: "2026-12-08T10:00:00Z",
          updated_at: "2026-12-08T10:05:00Z",
          proposed_resolution: null,
          verification_status: "succeeded",
          escalation_reason: null,
        });
      }
      if (url.includes("/api/v1/customer/workflows")) {
        return jsonResponse({
          workflows: [
            {
              thread_id: uuid,
              workflow_reference: "WF-000005",
              current_stage: "completed",
              workflow_status: "completed",
              needs_information: false,
              started_at: "2026-12-08T10:00:00Z",
              updated_at: "2026-12-08T10:05:00Z",
            },
          ],
          limit: 50,
          offset: 0,
        });
      }
      return jsonResponse({}, 404);
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const router = createMemoryRouter(
      [
        { path: "/login", element: <LoginPage /> },
        {
          path: "/customer",
          element: (
            <ProtectedRouteBoundary requiredRole="customer">
              <CustomerLayout />
            </ProtectedRouteBoundary>
          ),
          children: [
            { index: true, element: <CustomerDashboardPage /> },
            { path: "requests", element: <CustomerRequestsPage /> },
            { path: "requests/:threadId", element: <CustomerRequestDetailPage /> },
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

    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Email address"), "customer@example.com");
    await user.type(screen.getByLabelText("Password"), "Secret!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    expect(await screen.findByText("WF-000005")).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(uuid);

    await user.click(screen.getByRole("link", { name: "View" }));
    await waitFor(() => {
      expect(router.state.location.pathname).toBe(`/customer/requests/${uuid}`);
    });
    expect(await screen.findByRole("heading", { name: "WF-000005" })).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(uuid);
  });

  it("displays WF-000005 in reviewer queue, detail, and audit views while keeping UUID routing", async () => {
    const uuid = "f682880c8af04f81ab7573a94816ecea";
    const account: AuthenticatedAccount = {
      account_id: 2,
      email: "reviewer@example.com",
      role: "reviewer",
      customer_id: null,
      reviewer_id: "rev_01",
      reviewer_role: "support_supervisor",
      is_active: true,
    };
    const loginPayload: LoginResponse = {
      access_token: "rev-tok",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2099-01-01T00:00:00Z",
      account,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (
        url.endsWith(`/api/v1/reviewer/workflows/${uuid}/audit`) ||
        url.endsWith("/api/v1/reviewer/workflows/WF-000005/audit")
      ) {
        return jsonResponse({
          thread_id: uuid,
          workflow_reference: "WF-000005",
          events: [],
        });
      }
      if (
        url.endsWith(`/api/v1/reviewer/workflows/${uuid}`) ||
        url.endsWith("/api/v1/reviewer/workflows/WF-000005")
      ) {
        return jsonResponse({
          thread_id: uuid,
          workflow_reference: "WF-000005",
          customer_id: 19,
          customer_name: "Aarav Sharma",
          customer_request: "Refund",
          current_stage: "completed",
          workflow_status: "completed",
          resumed: true,
          started_at: "2026-12-08T10:00:00Z",
          updated_at: "2026-12-08T10:05:00Z",
          investigation_summary: "Done",
          verified_facts: [],
          policy_citations: [],
          proposed_resolution: null,
          risk_assessment: null,
          approval_id: "apr_1",
          approval_status: "approved",
          execution_status: null,
          verification_status: "succeeded",
          escalation_reason: null,
        });
      }
      if (url.includes("/api/v1/reviewer/workflows")) {
        return jsonResponse({
          workflows: [
            {
              thread_id: uuid,
              workflow_reference: "WF-000005",
              approval_id: "apr_1",
              customer_id: 19,
              resolution_type: "refund",
              amount_minor: 75000,
              currency: "INR",
              risk_level: "medium",
              approval_status: "approved",
              requester_id: "cust:19",
              reviewer_id: "rev_01",
              created_at: "2026-12-08T10:00:00Z",
              updated_at: "2026-12-08T10:05:00Z",
            },
          ],
          limit: 10,
          offset: 0,
        });
      }
      return jsonResponse({}, 404);
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const router = createMemoryRouter(
      [
        { path: "/login", element: <LoginPage /> },
        {
          path: "/reviewer",
          element: (
            <ProtectedRouteBoundary requiredRole="reviewer">
              <ReviewerLayout />
            </ProtectedRouteBoundary>
          ),
          children: [
            { index: true, element: <div>Reviewer Home</div> },
            { path: "queue", element: <ReviewerQueuePage /> },
            { path: "workflows/:threadId", element: <ReviewerWorkflowDetailPage /> },
            { path: "workflows/:threadId/audit", element: <ReviewerAuditPage /> },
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

    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Email address"), "reviewer@example.com");
    await user.type(screen.getByLabelText("Password"), "Secret!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/reviewer"));

    await router.navigate("/reviewer/queue");
    expect(await screen.findByText("WF-000005")).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(uuid);

    await user.click(screen.getByRole("button", { name: "Inspect" }));
    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/reviewer/workflows/WF-000005");
    });
    expect(await screen.findByRole("heading", { name: "WF-000005" })).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(uuid);

    await user.click(screen.getByRole("button", { name: "Audit History" }));
    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/reviewer/workflows/WF-000005/audit");
    });
    expect(
      await screen.findByText("Workflow Reference: WF-000005"),
    ).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(uuid);
  });
});
