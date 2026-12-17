import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { CustomerLayout } from "@/app/layouts/CustomerLayout";
import { PublicLayout } from "@/app/layouts/PublicLayout";
import { AuthProvider } from "@/features/auth/AuthContext";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";
import {
  buildWorkflowStages,
  CustomerRequestDetailPage,
} from "@/features/customer/CustomerRequestDetailPage";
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
      workflow_reference: "WF-000101",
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

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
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
      await screen.findByRole("heading", { name: "WF-000101" }),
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

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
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
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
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

  it("maps escalated, completed, failed, needs_information, and running workflow stages accurately", () => {
    const baseDetail: CustomerWorkflowDetail = {
      thread_id: "thr_stage_test",
      customer_request: "Return request",
      current_stage: "investigation",
      workflow_status: "running",
      resumed: false,
      needs_information: false,
      started_at: "2026-12-06T12:00:00Z",
      updated_at: "2026-12-06T12:01:00Z",
      investigation_summary: null,
      verified_facts: [],
      evidence_references: [],
      supporting_citations: [],
      proposed_resolution: null,
      verification_status: null,
      escalation_reason: null,
    };

    // 1. Escalated workflow (the previous failure mode)
    const escalatedStages = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "escalated",
      current_stage: "escalation",
      escalation_reason: "Please clarify which order item you want to return.",
    });
    expect(escalatedStages.some((s) => s.state === "active")).toBe(false);
    expect(escalatedStages.find((s) => s.key === "investigation")?.state).toBe("upcoming");
    expect(escalatedStages.find((s) => s.key === "escalation")).toEqual({
      key: "escalation",
      label: "Escalation",
      state: "escalated",
    });

    // 1b. Historical escalated workflow with prior investigation/policy progress and no proposal
    const escalatedNoProposal = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "escalated",
      current_stage: "escalation",
      investigation_summary: "Verified order.",
      supporting_citations: [
        {
          policy_id: "POL-RET-001",
          policy_title: "Return Policy",
          section_title: "Exceptions",
          version: "1.0.0",
        },
      ],
      proposed_resolution: null,
      escalation_reason: "Special circumstances require supervisor review.",
    });
    expect(escalatedNoProposal.find((s) => s.key === "investigation")?.state).toBe("done");
    expect(escalatedNoProposal.find((s) => s.key === "policy")?.state).toBe("done");
    expect(escalatedNoProposal.find((s) => s.key === "resolution")?.state).toBe("skipped");
    expect(escalatedNoProposal.find((s) => s.key === "awaiting_approval")?.state).toBe("skipped");
    expect(escalatedNoProposal.find((s) => s.key === "escalation")?.state).toBe("escalated");

    // 1c. Escalated workflow with a generated ESCALATION recommendation proposal
    const escalatedWithProposal = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "escalated",
      current_stage: "escalation",
      investigation_summary: "Verified order.",
      supporting_citations: [
        {
          policy_id: "POL-DMG-001",
          policy_title: "Damaged Product Policy",
          section_title: "1. Reporting Transit Damage",
          version: "1.0.0",
        },
      ],
      proposed_resolution: {
        resolution_type: "escalation",
        proposed_action: "Open a damaged_item ticket and escalate for supervisor review.",
        explanation: "Transit damage requires supervisor review.",
        estimated_refund_minor: null,
        currency: null,
        missing_information: [],
        supporting_citations: [],
      },
      escalation_reason: "Damaged item requires supervisor review.",
    });
    expect(escalatedWithProposal.find((s) => s.key === "investigation")?.state).toBe("done");
    expect(escalatedWithProposal.find((s) => s.key === "policy")?.state).toBe("done");
    expect(escalatedWithProposal.find((s) => s.key === "resolution")?.state).toBe("done");
    expect(escalatedWithProposal.find((s) => s.key === "awaiting_approval")?.state).toBe("skipped");
    expect(escalatedWithProposal.find((s) => s.key === "escalation")?.state).toBe("escalated");

    // 2. Completed workflow (verified)
    const completedVerified = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "completed",
      current_stage: "completed",
      verification_status: "succeeded",
    });
    expect(completedVerified.every((s) => s.state === "done")).toBe(true);

    // 2b. Completed workflow (informational / no verification required)
    const completedInfo = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "completed",
      current_stage: "completed",
      verification_status: null,
    });
    expect(completedInfo.slice(0, 3).every((s) => s.state === "done")).toBe(true);
    expect(completedInfo.slice(3).every((s) => s.state === "skipped")).toBe(true);

    // 3. Failed workflow at policy stage and at terminal failed stage
    const failedAtPolicy = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "failed",
      current_stage: "policy",
      investigation_summary: "Verified order.",
    });
    expect(failedAtPolicy.some((s) => s.state === "active")).toBe(false);
    expect(failedAtPolicy.find((s) => s.key === "investigation")?.state).toBe("done");
    expect(failedAtPolicy.find((s) => s.key === "policy")?.state).toBe("failed");
    expect(failedAtPolicy.find((s) => s.key === "resolution")?.state).toBe("upcoming");

    const failedTerminal = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "failed",
      current_stage: "failed",
      investigation_summary: "Verified order.",
    });
    expect(failedTerminal.some((s) => s.state === "active")).toBe(false);
    expect(failedTerminal.find((s) => s.key === "investigation")?.state).toBe("done");
    expect(failedTerminal.find((s) => s.key === "failed")?.state).toBe("failed");

    // 4. Needs information workflow
    const needsInfoStages = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "needs_information",
      current_stage: "investigation",
      needs_information: true,
    });
    expect(needsInfoStages.some((s) => s.state === "active")).toBe(false);
    expect(needsInfoStages.find((s) => s.key === "investigation")?.state).toBe("needs_input");

    // 5. Normal running workflows at investigation, policy, and resolution stages
    const runningInv = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "running",
      current_stage: "investigation",
    });
    expect(runningInv[0]?.state).toBe("active");
    expect(runningInv.slice(1).every((s) => s.state === "upcoming")).toBe(true);

    const runningPolicy = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "running",
      current_stage: "policy",
    });
    expect(runningPolicy[0]?.state).toBe("done");
    expect(runningPolicy[1]?.state).toBe("active");
    expect(runningPolicy.slice(2).every((s) => s.state === "upcoming")).toBe(true);

    const runningResolution = buildWorkflowStages({
      ...baseDetail,
      workflow_status: "running",
      current_stage: "resolution",
    });
    expect(runningResolution[0]?.state).toBe("done");
    expect(runningResolution[1]?.state).toBe("done");
    expect(runningResolution[2]?.state).toBe("active");
    expect(runningResolution.slice(3).every((s) => s.state === "upcoming")).toBe(true);
  });

  it("never renders Investigation as In Progress for an escalated workflow", async () => {
    const account = makeCustomerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-esc-1",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-06T18:00:00Z",
      account,
    };
    const escalatedDetail: CustomerWorkflowDetail = {
      thread_id: "thr_esc_reg_1",
      customer_request: "I received the product and would like to return it and request a refund.",
      current_stage: "escalation",
      workflow_status: "escalated",
      resumed: false,
      needs_information: false,
      started_at: "2026-12-06T12:02:04Z",
      updated_at: "2026-12-06T12:02:51Z",
      investigation_summary: null,
      verified_facts: [],
      evidence_references: [],
      supporting_citations: [],
      proposed_resolution: null,
      verification_status: null,
      escalation_reason: "Please share your order ID so we can verify eligibility.",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith("/api/v1/customer/workflows")) return jsonResponse({ items: [], total: 0 }, 200);
      if (url.endsWith("/api/v1/customer/workflows/thr_esc_reg_1")) {
        return jsonResponse(escalatedDetail, 200);
      }
      return jsonResponse({}, 404);
    });

    const user = userEvent.setup();
    const { router } = renderDetailApp();

    await user.type(screen.getByLabelText("Email address"), "aarav@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/customer"));

    await router.navigate("/customer/requests/thr_esc_reg_1");
    const progressList = await screen.findByRole("list", { name: "Workflow progress" });
    const listQueries = within(progressList);

    expect(listQueries.queryByText("In Progress")).not.toBeInTheDocument();
    expect(listQueries.getByText("Escalation")).toBeInTheDocument();
    expect(listQueries.getByText("Escalated")).toBeInTheDocument();
    expect(
      screen.getByText("Please share your order ID so we can verify eligibility."),
    ).toBeInTheDocument();
  });
});
