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

function renderNewRequestApp(queryClient?: QueryClient) {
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
          { path: "requests/new", element: <CustomerNewRequestPage /> },
          { path: "requests/:threadId", element: <div>Created Workflow Detail</div> },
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

describe("Customer Support Request Creation", () => {
  it("validates required description, submits valid payload without identity fields, invalidates cache, and navigates", async () => {
    const account = makeCustomerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-new-req",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };
    const createdWorkflow: CustomerWorkflowDetail = {
      thread_id: "thr_created_123",
      current_stage: "completed",
      workflow_status: "completed",
      resumed: false,
      needs_information: false,
      started_at: "2026-12-05T16:55:00Z",
      updated_at: "2026-12-05T16:55:05Z",
      proposed_resolution: null,
      verification_status: null,
      escalation_reason: null,
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.includes("/api/v1/customer/orders")) {
        return jsonResponse(
          {
            orders: [
              {
                order_id: 77,
                status: "delivered",
                currency: "INR",
                total_amount_minor: 149900,
                delivered_at: "2026-12-01T10:00:00Z",
                created_at: "2026-11-28T10:00:00Z",
              },
            ],
            limit: 50,
            offset: 0,
          },
          200,
        );
      }
      if (url.endsWith("/api/v1/customer/workflows") && init?.method === "POST") {
        return jsonResponse(createdWorkflow, 201);
      }
      return jsonResponse({}, 404);
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");

    const user = userEvent.setup();
    const { router } = renderNewRequestApp(queryClient);

    await user.type(screen.getByLabelText("Email address"), "aarav@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/customer"));

    await router.navigate("/customer/requests/new");
    expect(
      await screen.findByRole("heading", { name: "Submit Support Request" }),
    ).toBeInTheDocument();

    // 1. Required-field validation blocks empty submission
    await user.click(screen.getByRole("button", { name: "Submit Support Request" }));
    expect(await screen.findByText("Please describe your support issue.")).toBeInTheDocument();

    // 2. Fill form and submit
    await user.type(
      screen.getByLabelText("Problem Description"),
      "My headphones arrived with a cracked headband.",
    );
    await user.selectOptions(screen.getByLabelText("Order Reference (Optional)"), "77");
    await user.click(screen.getByLabelText("Damaged Product"));

    await user.click(screen.getByRole("button", { name: "Submit Support Request" }));

    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/customer/requests/thr_created_123");
    });

    const postCall = fetchSpy.mock.calls.find(
      ([u, opts]) =>
        String(u).endsWith("/api/v1/customer/workflows") && opts?.method === "POST",
    );
    expect(postCall).toBeDefined();
    const sentBody = JSON.parse(String(postCall?.[1]?.body));
    expect(sentBody).toEqual({
      customer_request: "My headphones arrived with a cracked headband.",
      order_id: 77,
      requested_policy_categories: ["damaged_product"],
    });
    expect(sentBody.customer_id).toBeUndefined();
    expect(sentBody.role).toBeUndefined();
    expect(sentBody.reviewer_id).toBeUndefined();
    expect(sentBody.trusted_customer_context).toBeUndefined();

    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: ["customer", 100, "workflows"],
    });
  });

  it("prevents duplicate submissions while pending and preserves input on network or 422 errors", async () => {
    const account = makeCustomerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-err-req",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    let postCount = 0;
    let mode: "slow-network-fail" | "validation-422" = "slow-network-fail";
    let releaseSlow!: () => void;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.includes("/api/v1/customer/orders")) {
        return jsonResponse({ orders: [], limit: 50, offset: 0 }, 200);
      }
      if (url.endsWith("/api/v1/customer/workflows") && init?.method === "POST") {
        postCount += 1;
        if (mode === "slow-network-fail") {
          await new Promise<void>((resolve) => {
            releaseSlow = resolve;
          });
          throw new TypeError("Failed to fetch");
        }
        return jsonResponse({ detail: "customer_request is invalid." }, 422);
      }
      return jsonResponse({}, 404);
    });

    const user = userEvent.setup();
    const { router } = renderNewRequestApp();

    await user.type(screen.getByLabelText("Email address"), "aarav@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/customer"));

    await router.navigate("/customer/requests/new");
    const textarea = await screen.findByLabelText("Problem Description");
    await user.type(textarea, "Requesting return for defective item.");

    const submitBtn = screen.getByRole("button", { name: "Submit Support Request" });
    await user.click(submitBtn);
    // Attempt duplicate click while pending
    await user.click(screen.getByRole("button", { name: "Submitting..." }));
    expect(postCount).toBe(1);

    // Release slow call to trigger network error
    releaseSlow();
    expect(
      await screen.findByText("Unable to reach the ResolveAI API server."),
    ).toBeInTheDocument();
    // Entered value is preserved
    expect(screen.getByLabelText("Problem Description")).toHaveValue(
      "Requesting return for defective item.",
    );

    // Now simulate 422 backend validation error
    mode = "validation-422";
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("customer_request is invalid.")).toBeInTheDocument();
  });

  it("supports refund item selection, quantity bounds, select-all, subtotal, order switching, and empty selection guard", async () => {
    const account = makeCustomerAccount();
    const loginPayload: LoginResponse = {
      access_token: "token-refund-items",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };
    const createdWorkflow: CustomerWorkflowDetail = {
      thread_id: "thr_refund_items_456",
      current_stage: "awaiting_approval",
      workflow_status: "awaiting_approval",
      resumed: false,
      needs_information: false,
      started_at: "2026-12-05T16:55:00Z",
      updated_at: "2026-12-05T16:55:05Z",
      proposed_resolution: null,
      verification_status: null,
      escalation_reason: null,
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.includes("/api/v1/customer/orders")) {
        return jsonResponse(
          {
            orders: [
              {
                order_id: 18,
                status: "delivered",
                currency: "INR",
                total_amount_minor: 2699700,
                delivered_at: "2026-11-28T11:00:00Z",
                created_at: "2026-11-24T11:00:00Z",
                items: [
                  {
                    order_item_id: 6,
                    product_name: "PixelEdge 27-inch QHD Monitor",
                    quantity: 1,
                    unit_price_minor: 2499900,
                  },
                  {
                    order_item_id: 7,
                    product_name: "Braided USB-C 100W Cable (2m)",
                    quantity: 2,
                    unit_price_minor: 99900,
                  },
                ],
              },
              {
                order_id: 19,
                status: "delivered",
                currency: "INR",
                total_amount_minor: 50000,
                delivered_at: "2026-11-29T11:00:00Z",
                created_at: "2026-11-25T11:00:00Z",
                items: [
                  {
                    order_item_id: 11,
                    product_name: "Wireless Mouse",
                    quantity: 1,
                    unit_price_minor: 50000,
                  },
                ],
              },
            ],
            limit: 50,
            offset: 0,
          },
          200,
        );
      }
      if (url.endsWith("/api/v1/customer/workflows") && init?.method === "POST") {
        return jsonResponse(createdWorkflow, 201);
      }
      return jsonResponse({}, 404);
    });

    const user = userEvent.setup();
    const { router } = renderNewRequestApp();

    await user.type(screen.getByLabelText("Email address"), "aarav@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/customer"));

    await router.navigate("/customer/requests/new");
    await screen.findByRole("heading", { name: "Submit Support Request" });

    await user.type(
      screen.getByLabelText("Problem Description"),
      "Please refund my defective cable and monitor.",
    );
    await user.click(screen.getByLabelText("Refund"));
    await user.selectOptions(screen.getByLabelText("Order Reference (Optional)"), "18");

    // Items appear for Order #18
    expect(await screen.findByText("PixelEdge 27-inch QHD Monitor")).toBeInTheDocument();
    expect(screen.getByText("Braided USB-C 100W Cable (2m)")).toBeInTheDocument();

    // Empty refund selection prevents submission
    await user.click(screen.getByRole("button", { name: "Submit Support Request" }));
    expect(
      await screen.findByText("Please select at least one item to refund."),
    ).toBeInTheDocument();

    // Select individual item and adjust quantity up to max (2)
    await user.click(screen.getByLabelText(/Braided USB-C 100W Cable/i));
    const qtySelect = screen.getByLabelText("Quantity for Braided USB-C 100W Cable (2m)");
    expect(qtySelect.querySelectorAll("option")).toHaveLength(2);
    await user.selectOptions(qtySelect, "2");
    expect(screen.getByText("₹1,998.00")).toBeInTheDocument();

    // Select all items -> full order subtotal ₹26,997.00
    await user.click(screen.getByLabelText("Select all items"));
    expect(screen.getByText("₹26,997.00")).toBeInTheDocument();

    // Switching orders clears previous item selections
    await user.selectOptions(screen.getByLabelText("Order Reference (Optional)"), "19");
    expect(await screen.findByText("Wireless Mouse")).toBeInTheDocument();
    expect(screen.queryByText("PixelEdge 27-inch QHD Monitor")).not.toBeInTheDocument();
    expect(screen.getByLabelText(/Wireless Mouse/i)).not.toBeChecked();

    // Switch back to Order #18, select cable qty 2, and submit
    await user.selectOptions(screen.getByLabelText("Order Reference (Optional)"), "18");
    await user.click(await screen.findByLabelText(/Braided USB-C 100W Cable/i));
    await user.selectOptions(
      screen.getByLabelText("Quantity for Braided USB-C 100W Cable (2m)"),
      "2",
    );
    await user.click(screen.getByRole("button", { name: "Submit Support Request" }));

    await waitFor(() => {
      expect(router.state.location.pathname).toBe(
        "/customer/requests/thr_refund_items_456",
      );
    });

    const postCall = fetchSpy.mock.calls.find(
      ([u, opts]) =>
        String(u).endsWith("/api/v1/customer/workflows") && opts?.method === "POST",
    );
    expect(postCall).toBeDefined();
    const sentBody = JSON.parse(String(postCall?.[1]?.body));
    expect(sentBody).toEqual({
      customer_request: "Please refund my defective cable and monitor.",
      order_id: 18,
      requested_policy_categories: ["refund"],
      selected_refund_items: [{ order_item_id: 7, quantity: 2 }],
    });
    expect(sentBody.customer_id).toBeUndefined();
  });
});
