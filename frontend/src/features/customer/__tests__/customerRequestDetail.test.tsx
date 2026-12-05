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
import { CustomerRequestDetailPage } from "@/features/customer/CustomerRequestDetailPage";
import type {
  AuthenticatedAccount,
  CustomerWorkflowDetail,
  LoginResponse,
} from "@/types/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeCustomerAccount(): AuthenticatedAccount {
  return {
    account_id: 1,
    email: "aarav@example.com",
    role: "customer",
    customer_id: 100,
    reviewer_id: null,
    reviewer_role: null,
    is_active: true,
  };
}

function renderDetailApp(queryClient?: QueryClient) {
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
            <CustomerLayout />
          </ProtectedRouteBoundary>
        ),
        children: [
          { index: true, element: <div>Dashboard</div> },
          { path: "requests", element: <div>Requests List</div> },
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

  return { router, queryClient: client };
}

describe("Customer Workflow Detail and Progress Page", () => {
  it("renders authoritative workflow detail, timeline, citations, and proposal distinction without clarification form", async () => {
    const account = makeCustomerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-det-1",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };
    const detailPayload: CustomerWorkflowDetail = {
      thread_id: "thr_awaiting_1",
      customer_request: "I would like to return my headphones.",
      current_stage: "awaiting_approval",
      workflow_status: "awaiting_approval",
      resumed: false,
      needs_information: false,
      started_at: "2026-12-05T10:00:00Z",
      updated_at: "2026-12-05T10:02:00Z",
      investigation_summary: "Order delivered 4 days ago.",
      verified_facts: ["Order #101: status=delivered."],
      evidence_references: [{ tool_name: "get_order_details", summary: "Succeeded" }],
      supporting_citations: [
        {
          policy_id: "POL-RET-001",
          policy_title: "Return Policy",
          section_title: "Eligibility Window",
          version: "1.0.0",
          supporting_text: "Customers may request a return within 30 calendar days.",
        },
      ],
      proposed_resolution: {
        resolution_type: "refund",
        proposed_action: "Issue full refund",
        explanation: "Eligible under 30-day return policy.",
        estimated_refund_minor: 150000,
        currency: "INR",
        missing_information: [],
        supporting_citations: [
          {
            policy_id: "POL-RET-001",
            policy_title: "Return Policy",
            section_title: "Eligibility Window",
            version: "1.0.0",
          },
        ],
      },
      verification_status: null,
      escalation_reason: null,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) return jsonResponse(account, 200);
      if (url.endsWith("/api/v1/customer/workflows/thr_awaiting_1")) {
        return jsonResponse(detailPayload, 200);
      }
      return jsonResponse({}, 404);
    });

    const user = userEvent.setup();
    const { router } = renderDetailApp();

    await user.type(screen.getByLabelText("Email address"), "aarav@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/customer"));

    await router.navigate("/customer/requests/thr_awaiting_1");

    expect(
      await screen.findByText("Support Request #thr_awaiting_1"),
    ).toBeInTheDocument();
    expect(screen.getByText("Under Review")).toBeInTheDocument();
    expect(
      screen.getByRole("list", { name: "Workflow progress" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Proposal — Pending Human Approval")).toBeInTheDocument();
    expect(screen.getByText("Return Policy (POL-RET-001)")).toBeInTheDocument();
    expect(screen.getByText(/Section: Eligibility Window · Version 1.0.0/)).toBeInTheDocument();
    expect(screen.getByText("I would like to return my headphones.")).toBeInTheDocument();
    expect(screen.getByText("Order delivered 4 days ago.")).toBeInTheDocument();
    expect(screen.getByText("Order #101: status=delivered.")).toBeInTheDocument();
    expect(
      screen.getByText("Customers may request a return within 30 calendar days."),
    ).toBeInTheDocument();

    // Clarification form must NOT render when status is awaiting_approval
    expect(
      screen.queryByText("Additional Information Needed"),
    ).not.toBeInTheDocument();

    // Sensitive internal fields must never appear
    expect(document.body.textContent).not.toContain("execution_authorization");
    expect(document.body.textContent).not.toContain("proposal_fingerprint");
  });

  it("handles 403 and 404 responses safely", async () => {
    const account = makeCustomerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-det-err",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) return jsonResponse(account, 200);
      if (url.endsWith("/api/v1/customer/workflows/thr_forbidden")) {
        return jsonResponse({ detail: "Ownership denied" }, 403);
      }
      if (url.endsWith("/api/v1/customer/workflows/thr_missing")) {
        return jsonResponse({ detail: "Not found" }, 404);
      }
      return jsonResponse({}, 500);
    });

    const user = userEvent.setup();
    const { router } = renderDetailApp();

    await user.type(screen.getByLabelText("Email address"), "aarav@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/customer"));

    await router.navigate("/customer/requests/thr_forbidden");
    expect(
      await screen.findByText("You do not have permission to view this support request."),
    ).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument();

    await router.navigate("/customer/requests/thr_missing");
    expect(
      await screen.findByText("This support request could not be found."),
    ).toBeInTheDocument();
  });

  it("submits clarification for NEEDS_INFORMATION, prevents duplicate submits, and invalidates cache", async () => {
    const account = makeCustomerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-clarify",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const needsInfoDetail: CustomerWorkflowDetail = {
      thread_id: "thr_needs_info",
      current_stage: "completed",
      workflow_status: "needs_information",
      resumed: false,
      needs_information: true,
      started_at: "2026-12-05T10:00:00Z",
      updated_at: "2026-12-05T10:01:00Z",
      proposed_resolution: {
        resolution_type: "request_information",
        proposed_action: "Request serial number",
        explanation: "Please provide the device serial number.",
        estimated_refund_minor: null,
        currency: null,
        missing_information: ["Device serial number"],
        supporting_citations: [],
      },
      verification_status: null,
      escalation_reason: null,
    };

    const resolvedDetail: CustomerWorkflowDetail = {
      ...needsInfoDetail,
      workflow_status: "completed",
      resumed: true,
      needs_information: false,
      updated_at: "2026-12-05T10:05:00Z",
      verification_status: "succeeded",
      proposed_resolution: {
        resolution_type: "refund",
        proposed_action: "Issue refund",
        explanation: "Serial verified; refund processed.",
        estimated_refund_minor: 50000,
        currency: "INR",
        missing_information: [],
        supporting_citations: [],
      },
    };

    let responded = false;
    let respondCalls = 0;
    let releaseRespond!: () => void;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) return jsonResponse(account, 200);
      if (
        url.endsWith("/api/v1/customer/workflows/thr_needs_info/respond") &&
        init?.method === "POST"
      ) {
        respondCalls += 1;
        await new Promise<void>((resolve) => {
          releaseRespond = resolve;
        });
        responded = true;
        return jsonResponse(resolvedDetail, 200);
      }
      if (url.endsWith("/api/v1/customer/workflows/thr_needs_info")) {
        return jsonResponse(responded ? resolvedDetail : needsInfoDetail, 200);
      }
      return jsonResponse({}, 404);
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");

    const user = userEvent.setup();
    const { router } = renderDetailApp(queryClient);

    await user.type(screen.getByLabelText("Email address"), "aarav@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/customer"));

    await router.navigate("/customer/requests/thr_needs_info");
    expect(await screen.findByText("Additional Information Needed")).toBeInTheDocument();
    expect(screen.getByText("Device serial number")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Your Response"), "SN-123456");
    await user.click(screen.getByRole("button", { name: "Submit Clarification" }));
    // Duplicate click while pending
    await user.click(screen.getByRole("button", { name: "Submitting..." }));
    expect(respondCalls).toBe(1);

    releaseRespond();

    expect(await screen.findByText("Verified (succeeded)")).toBeInTheDocument();
    expect(
      screen.queryByText("Additional Information Needed"),
    ).not.toBeInTheDocument();
    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: ["customer", 100, "workflows"],
    });
  });
});
