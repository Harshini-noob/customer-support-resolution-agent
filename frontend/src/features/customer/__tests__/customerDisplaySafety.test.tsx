import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { CustomerLayout } from "@/app/layouts/CustomerLayout";
import { PublicLayout } from "@/app/layouts/PublicLayout";
import { AuthProvider } from "@/features/auth/AuthContext";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";
import { CustomerNewRequestPage } from "@/features/customer/CustomerNewRequestPage";
import { CustomerRequestDetailPage } from "@/features/customer/CustomerRequestDetailPage";
import { CustomerRequestsPage } from "@/features/customer/CustomerRequestsPage";
import {
  formatCustomerText,
  getCustomerStageLabel,
} from "@/features/customer/customerFormatters";
import type {
  AuthenticatedAccount,
  CustomerWorkflowDetail,
  CustomerWorkflowSummary,
  LoginResponse,
} from "@/types/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const account: AuthenticatedAccount = {
  account_id: 7,
  email: "safety@example.com",
  role: "customer",
  customer_id: 700,
  reviewer_id: null,
  reviewer_role: null,
  is_active: true,
};

const loginPayload: LoginResponse = {
  access_token: "token-safety",
  token_type: "bearer",
  expires_in: 1800,
  expires_at: "2026-12-05T18:00:00Z",
  account,
};

type RouteHandler = (url: string, init?: RequestInit) => Response | undefined;

function mockApi(handler: RouteHandler) {
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input);
    if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
    if (url.endsWith("/api/v1/auth/me")) {
      return new Headers(init?.headers).has("Authorization")
        ? jsonResponse(account, 200)
        : jsonResponse({ detail: "Authentication required." }, 401);
    }
    return handler(url, init) ?? jsonResponse({ detail: "Not found" }, 404);
  });
}

async function renderAndLogin(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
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
            <CustomerLayout />
          </ProtectedRouteBoundary>
        ),
        children: [
          { index: true, element: <div>Dashboard</div> },
          { path: "requests", element: <CustomerRequestsPage /> },
          { path: "requests/new", element: <CustomerNewRequestPage /> },
          { path: "requests/:threadId", element: <CustomerRequestDetailPage /> },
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

  const user = userEvent.setup();
  await user.type(screen.getByLabelText("Email address"), account.email);
  await user.type(screen.getByLabelText("Password"), "ValidPass!123");
  await user.click(screen.getByRole("button", { name: "Sign In" }));
  await waitFor(() => expect(router.state.location.pathname).toBe("/customer"));
  await router.navigate(path);
  return { user, router };
}

describe("Customer display safety", () => {
  it("maps every backend workflow stage to a readable label", () => {
    const backendStages = [
      "investigation",
      "policy",
      "resolution",
      "risk_assessment",
      "awaiting_approval",
      "execution",
      "verification",
      "escalation",
      "completed",
      "failed",
    ];
    for (const stage of backendStages) {
      const label = getCustomerStageLabel(stage);
      expect(label).not.toContain("_");
      expect(label).not.toBe(stage);
    }
    expect(getCustomerStageLabel("risk_assessment")).toBe("Risk Assessment");
    expect(getCustomerStageLabel("verification")).toBe("Outcome Verification");
    expect(getCustomerStageLabel("some_future_stage")).toBe("Some Future Stage");
  });

  it("strips markdown and raw enum identifiers from customer-facing text", () => {
    expect(
      formatCustomerText(
        "Resolution type 'return_rejection' is not supported for automated execution.",
      ),
    ).toBe(
      "Resolution type Return / Refund Rejection is not supported for automated execution.",
    );
    expect(formatCustomerText("## Outcome\n- **Refund** of `INR` 500 approved")).toBe(
      "Outcome\nRefund of INR 500 approved",
    );
    expect(formatCustomerText("Status is awaiting_approval now.")).toBe(
      "Status is Awaiting Approval now.",
    );
    expect(formatCustomerText("Plain text stays the same.")).toBe(
      "Plain text stays the same.",
    );
  });

  it("renders escalation notes without enum or markdown leakage and uses a plain link for navigation", async () => {
    const detail: CustomerWorkflowDetail = {
      thread_id: "6f1c2a8e-0000-4000-8000-000000000001",
      workflow_reference: "WF-000042",
      customer_request: "Please process my return.",
      current_stage: "risk_assessment",
      workflow_status: "escalated",
      resumed: false,
      needs_information: false,
      started_at: "2026-12-05T10:00:00Z",
      updated_at: "2026-12-05T10:02:00Z",
      investigation_summary: null,
      verified_facts: [],
      evidence_references: [],
      supporting_citations: [],
      proposed_resolution: {
        resolution_type: "return_rejection",
        proposed_action: "**Decline** the return request",
        explanation: "The `return_window` has expired.",
        estimated_refund_minor: null,
        currency: null,
        missing_information: [],
        supporting_citations: [],
      },
      verification_status: null,
      escalation_reason:
        "Resolution type 'return_rejection' is not supported for automated execution and requires specialist review.",
    };
    mockApi((url) =>
      url.endsWith(`/api/v1/customer/workflows/${detail.thread_id}`)
        ? jsonResponse(detail, 200)
        : undefined,
    );

    await renderAndLogin(`/customer/requests/${detail.thread_id}`);

    expect(await screen.findByRole("heading", { name: "WF-000042" })).toBeInTheDocument();
    expect(screen.getByText("Current stage: Risk Assessment")).toBeInTheDocument();
    expect(
      screen.getByText(
        "Resolution type Return / Refund Rejection is not supported for automated execution and requires specialist review.",
      ),
    ).toBeInTheDocument();
    expect(screen.getByText("Decline the return request")).toBeInTheDocument();
    expect(screen.getByText("The Return Window has expired.")).toBeInTheDocument();

    const text = document.body.textContent ?? "";
    expect(text).not.toContain("return_rejection");
    expect(text).not.toContain("risk_assessment");
    expect(text).not.toContain("**");
    expect(text).not.toContain("`");
    expect(text).not.toContain(detail.thread_id);

    const backLink = screen.getByRole("link", { name: "Back to Requests" });
    expect(backLink).toHaveAttribute("href", "/customer/requests");
    expect(backLink.querySelector("button")).toBeNull();
    expect(document.querySelector("a button, button a")).toBeNull();
  });

  it("shows a reviewer-approved return rejection as a final decision without payment action", async () => {
    const detail: CustomerWorkflowDetail = {
      thread_id: "6f1c2a8e-0000-4000-8000-000000000002",
      workflow_reference: "WF-000043",
      customer_request: "Refund my headphones again please.",
      current_stage: "completed",
      workflow_status: "completed",
      resumed: true,
      needs_information: false,
      started_at: "2026-12-05T10:00:00Z",
      updated_at: "2026-12-05T10:05:00Z",
      investigation_summary: null,
      verified_facts: [],
      evidence_references: [],
      supporting_citations: [],
      proposed_resolution: {
        resolution_type: "return_rejection",
        proposed_action: "Reject repeat refund request.",
        explanation: "No refundable balance remains.",
        estimated_refund_minor: null,
        currency: null,
        missing_information: [],
        supporting_citations: [],
      },
      verification_status: null,
      escalation_reason: null,
      final_outcome: "return_rejection_finalized",
      final_outcome_explanation: "The selected item has already been refunded in full.",
    };
    mockApi((url) =>
      url.endsWith(`/api/v1/customer/workflows/${detail.thread_id}`)
        ? jsonResponse(detail, 200)
        : undefined,
    );

    await renderAndLogin(`/customer/requests/${detail.thread_id}`);

    expect(await screen.findByRole("heading", { name: "WF-000043" })).toBeInTheDocument();
    expect(screen.getByText("Final Decision — Request Declined")).toBeInTheDocument();
    expect(screen.queryByText("Proposed Resolution (Not Executed)")).toBeNull();
    expect(
      screen.getByText(/No payment action was taken\. The selected item has already been refunded in full\./),
    ).toBeInTheDocument();
    const text = document.body.textContent ?? "";
    expect(text).not.toContain("return_rejection_finalized");
  });

  it("keeps pagination safe when a later page of requests is empty", async () => {
    const page1: CustomerWorkflowSummary[] = Array.from({ length: 10 }, (_, idx) => ({
      thread_id: `thr_full_${idx}`,
      workflow_reference: `WF-00050${idx}`,
      current_stage: "completed",
      workflow_status: "completed",
      needs_information: false,
      started_at: "2026-12-01T10:00:00Z",
      updated_at: "2026-12-01T10:05:00Z",
    }));
    mockApi((url) => {
      if (!url.includes("/api/v1/customer/workflows")) return undefined;
      return url.includes("offset=10")
        ? jsonResponse({ workflows: [], limit: 10, offset: 10 }, 200)
        : jsonResponse({ workflows: page1, limit: 10, offset: 0 }, 200);
    });

    const { user } = await renderAndLogin("/customer/requests");

    expect(await screen.findByText("WF-000500")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Previous" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Next" }));

    expect(
      await screen.findByText("No support requests on page 2."),
    ).toBeInTheDocument();
    // Must not claim the customer has no requests at all.
    expect(
      screen.queryByText("You have no support requests yet."),
    ).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Next" })).toBeDisabled();
    const previous = screen.getByRole("button", { name: "Previous" });
    expect(previous).toBeEnabled();

    await user.click(previous);
    expect(await screen.findByText("WF-000500")).toBeInTheDocument();
    expect(screen.getByText("Page 1")).toBeInTheDocument();
  });

  it("shows an error with retry when orders fail to load on the new request page", async () => {
    let ordersCalls = 0;
    mockApi((url) => {
      if (!url.includes("/api/v1/customer/orders")) return undefined;
      ordersCalls += 1;
      return ordersCalls === 1
        ? jsonResponse({ detail: "Server unavailable." }, 500)
        : jsonResponse({ orders: [], limit: 50, offset: 0 }, 200);
    });

    const { user } = await renderAndLogin("/customer/requests/new");

    expect(
      await screen.findByText(/Unable to load your orders/),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(
      await screen.findByText("No orders found for your account."),
    ).toBeInTheDocument();
    expect(ordersCalls).toBe(2);
  });
});
