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
import { ReviewerWorkflowDetailPage } from "@/features/reviewer/ReviewerWorkflowDetailPage";
import type {
  AuthenticatedAccount,
  LoginResponse,
  ReviewerWorkflowDetail,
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

function makePendingDetail(): ReviewerWorkflowDetail {
  return {
    thread_id: "thr_rev_det_1",
    workflow_reference: "WF-000301",
    customer_id: 100,
    customer_name: "Ravi Kumar",
    customer_request: "Please refund my damaged laptop.",
    current_stage: "awaiting_approval",
    workflow_status: "awaiting_approval",
    resumed: false,
    started_at: "2026-12-05T10:00:00Z",
    updated_at: "2026-12-05T10:02:00Z",
    investigation_summary: "Order delivered 3 days ago; payment captured.",
    verified_facts: ["Order #501: status=delivered, total_minor=250000 INR."],
    policy_citations: [
      {
        policy_id: "POL-RET-001",
        policy_title: "Return Policy",
        section_title: "Damaged Goods",
        version: "1.0.0",
        supporting_text: "Damaged electronics qualify for a full refund.",
      },
    ],
    proposed_resolution: {
      resolution_type: "refund",
      proposed_action: "Issue full refund",
      explanation: "Verified damaged electronics within 30 days.",
      estimated_refund_minor: 250000,
      currency: "INR",
      missing_information: [],
      supporting_citations: [],
    },
    risk_assessment: {
      risk_level: "high",
      automatic_execution_allowed: false,
      human_approval_required: true,
      reason_codes: ["exceeds_mandatory_approval_threshold"],
      risk_factors: ["Refund exceeds 200000 INR minor units"],
      explanation: "Mandatory supervisor approval required.",
    },
    approval_id: "apr_det_1",
    approval_status: "pending",
    execution_status: null,
    verification_status: null,
    escalation_reason: null,
  };
}

function renderReviewerDetailApp(queryClient?: QueryClient) {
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
          { path: "workflows/:threadId", element: <ReviewerWorkflowDetailPage /> },
          { path: "workflows/:threadId/audit", element: <div>Audit Page</div> },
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

describe("Reviewer Workflow Detail and Decision UI", () => {
  it("renders detail sections, requires confirmation, approves with safe payload, and invalidates cache", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-rev-det",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const pendingDetail = makePendingDetail();
    const approvedDetail: ReviewerWorkflowDetail = {
      ...pendingDetail,
      current_stage: "completed",
      workflow_status: "completed",
      resumed: true,
      approval_status: "approved",
      verification_status: "succeeded",
      execution_status: {
        executed: true,
        verification_status: "succeeded",
        action_type: "refund",
        amount_minor: 250000,
        currency: "INR",
        idempotent_replay: false,
        message: "Refund executed and verified.",
      },
    };

    let currentDetail = pendingDetail;
    let approveCalls = 0;
    let releaseApprove!: () => void;

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (
        url.endsWith("/api/v1/reviewer/workflows/thr_rev_det_1/approve") &&
        init?.method === "POST"
      ) {
        approveCalls += 1;
        await new Promise<void>((resolve) => {
          releaseApprove = resolve;
        });
        currentDetail = approvedDetail;
        return jsonResponse(approvedDetail, 200);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_rev_det_1")) {
        return jsonResponse(currentDetail, 200);
      }
      return jsonResponse({}, 404);
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");

    const user = userEvent.setup();
    const { router } = renderReviewerDetailApp(queryClient);

    await user.type(screen.getByLabelText("Email address"), "supervisor@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/reviewer"));

    await router.navigate("/reviewer/workflows/thr_rev_det_1");

    expect(await screen.findByText("WF-000301")).toBeInTheDocument();
    expect(screen.getByText(/High-Risk Workflow/)).toBeInTheDocument();
    expect(screen.getByText("Please refund my damaged laptop.")).toBeInTheDocument();
    expect(screen.getByText("Order #501: status=delivered, total_minor=250000 INR.")).toBeInTheDocument();
    expect(screen.getByText("Return Policy (POL-RET-001)")).toBeInTheDocument();
    expect(screen.getByText("Proposed — Awaiting Approval")).toBeInTheDocument();

    // Sensitive internal fields absent
    expect(document.body.textContent).not.toContain("execution_authorization");
    expect(document.body.textContent).not.toContain("proposal_fingerprint");

    // Confirmation step required before approve request fires
    await user.click(screen.getByRole("button", { name: "Approve Resolution" }));
    expect(screen.getByRole("region", { name: "Confirm approval" })).toBeInTheDocument();
    expect(approveCalls).toBe(0);

    await user.type(
      screen.getByLabelText("Reviewer Comments (Optional)"),
      "Verified damage photo",
    );
    await user.click(screen.getByRole("button", { name: "Confirm Approval" }));
    // Duplicate click while pending
    await user.click(screen.getByRole("button", { name: "Approving..." }));
    expect(approveCalls).toBe(1);

    releaseApprove();

    expect(await screen.findByText("Workflow approved and resumed.")).toBeInTheDocument();
    expect(await screen.findByText("Executed (Succeeded)")).toBeInTheDocument();

    // Decision controls hidden after approval
    expect(screen.queryByText("Reviewer Decision")).not.toBeInTheDocument();

    const approveCall = fetchSpy.mock.calls.find(([u]) =>
      String(u).endsWith("/approve"),
    );
    const sentBody = JSON.parse(String(approveCall?.[1]?.body));
    expect(sentBody).toEqual({ comments: "Verified damage photo" });
    expect(sentBody.amount_minor).toBeUndefined();
    expect(sentBody.reviewer_id).toBeUndefined();
    expect(sentBody.proposal_fingerprint).toBeUndefined();

    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: ["reviewer", "rev_sup_01", "workflows"],
    });
  });

  it("validates rejection reason, rejects workflow, and handles 403/404", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-rev-rej",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const pendingDetail = makePendingDetail();
    const rejectedDetail: ReviewerWorkflowDetail = {
      ...pendingDetail,
      current_stage: "completed",
      workflow_status: "rejected",
      approval_status: "rejected",
    };

    let currentDetail = pendingDetail;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (
        url.endsWith("/api/v1/reviewer/workflows/thr_rev_det_1/reject") &&
        init?.method === "POST"
      ) {
        currentDetail = rejectedDetail;
        return jsonResponse(rejectedDetail, 200);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_rev_det_1")) {
        return jsonResponse(currentDetail, 200);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_403")) {
        return jsonResponse({ detail: "Reviewer role required." }, 403);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_404")) {
        return jsonResponse({ detail: "WorkflowThread was not found." }, 404);
      }
      return jsonResponse({}, 500);
    });

    const user = userEvent.setup();
    const { router } = renderReviewerDetailApp();

    await user.type(screen.getByLabelText("Email address"), "supervisor@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/reviewer"));

    await router.navigate("/reviewer/workflows/thr_rev_det_1");
    expect(await screen.findByText("WF-000301")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Reject Resolution" }));
    await user.click(screen.getByRole("button", { name: "Confirm Rejection" }));
    expect(
      await screen.findByText("A rejection reason is required."),
    ).toBeInTheDocument();

    await user.type(
      screen.getByLabelText("Rejection Reason (Required)"),
      "Missing damage proof",
    );
    await user.click(screen.getByRole("button", { name: "Confirm Rejection" }));

    expect(
      await screen.findByText("Workflow rejected. No financial action was executed."),
    ).toBeInTheDocument();
    expect(await screen.findByText("Rejected (No Execution)")).toBeInTheDocument();
    expect(screen.queryByText("Reviewer Decision")).not.toBeInTheDocument();

    // 403 and 404 handling
    await router.navigate("/reviewer/workflows/thr_403");
    expect(await screen.findByText("Access denied")).toBeInTheDocument();

    await router.navigate("/reviewer/workflows/thr_404");
    expect(await screen.findByText("Workflow not found")).toBeInTheDocument();
  });

  it("warns reviewers when a pending proposal requires manual follow-up instead of automated execution", async () => {
    const account = makeReviewerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-rev-manual",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const manualDetail: ReviewerWorkflowDetail = {
      ...makePendingDetail(),
      thread_id: "thr_rev_manual_1",
      workflow_reference: "WF-001978",
      proposed_resolution: {
        resolution_type: "return_rejection",
        proposed_action: "Reject refund request",
        explanation: "Order has zero remaining refundable balance.",
        estimated_refund_minor: null,
        currency: null,
        missing_information: [],
        supporting_citations: [],
      },
      risk_assessment: {
        risk_level: "medium",
        automatic_execution_allowed: false,
        human_approval_required: true,
        reason_codes: ["unsupported_auto_action_type"],
        risk_factors: [
          "Resolution type 'return_rejection' is not enabled for automatic execution.",
        ],
        explanation: "Medium-risk conditions require human approval before execution.",
      },
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith("/api/v1/reviewer/workflows/thr_rev_manual_1")) {
        return jsonResponse(manualDetail, 200);
      }
      return jsonResponse({}, 404);
    });

    const user = userEvent.setup();
    const { router } = renderReviewerDetailApp();

    await user.type(screen.getByLabelText("Email address"), "supervisor@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/reviewer"));

    await router.navigate("/reviewer/workflows/thr_rev_manual_1");

    expect(await screen.findByText("WF-001978")).toBeInTheDocument();
    expect(screen.getByText(/Manual follow-up only:/)).toBeInTheDocument();
    expect(screen.getByText(/does not support/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Approve Resolution" }));
    expect(
      screen.getByText(/Approving will not execute an automated payment or shipment action/i),
    ).toBeInTheDocument();
  });
});
