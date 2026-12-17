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
import { CustomerDashboardPage } from "@/features/customer/CustomerDashboardPage";
import { CustomerRequestsPage } from "@/features/customer/CustomerRequestsPage";
import { getCustomerStageLabel } from "@/features/customer/customerFormatters";
import type {
  AuthenticatedAccount,
  CustomerOrdersListResponse,
  CustomerProfile,
  CustomerWorkflowListResponse,
  LoginResponse,
} from "@/types/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeCustomerAccount(id: number, email: string): AuthenticatedAccount {
  return {
    account_id: id,
    email,
    role: "customer",
    customer_id: id * 100,
    reviewer_id: null,
    reviewer_role: null,
    is_active: true,
  };
}

function renderCustomerApp(initialPath = "/login", queryClient?: QueryClient) {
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
          { index: true, element: <CustomerDashboardPage /> },
          { path: "requests", element: <CustomerRequestsPage /> },
          { path: "requests/new", element: <div>New Request Page</div> },
          { path: "requests/:threadId", element: <div>Request Detail Page</div> },
        ],
      },
    ],
    { initialEntries: [initialPath] },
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

async function loginAsCustomer(
  account: AuthenticatedAccount,
  profile: CustomerProfile,
  workflows: CustomerWorkflowListResponse,
  orders: CustomerOrdersListResponse,
) {
  const loginPayload: LoginResponse = {
    access_token: `token-${account.account_id}`,
    token_type: "bearer",
    expires_in: 1800,
    expires_at: "2026-12-05T18:00:00Z",
    account,
  };

  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input);
    if (url.endsWith("/api/v1/auth/login")) {
      return jsonResponse(loginPayload, 200);
    }
    if (url.endsWith("/api/v1/auth/me")) {
      return new Headers(init?.headers).has("Authorization")
        ? jsonResponse(account, 200)
        : jsonResponse({ detail: "Authentication required." }, 401);
    }
    if (url.endsWith("/api/v1/customer/profile")) {
      return jsonResponse(profile, 200);
    }
    if (url.includes("/api/v1/customer/workflows")) {
      return jsonResponse(workflows, 200);
    }
    if (url.includes("/api/v1/customer/orders")) {
      return jsonResponse(orders, 200);
    }
    return jsonResponse({ detail: "Not found" }, 404);
  });
}

describe("Customer Dashboard and Requests List", () => {
  it("renders dashboard profile, derived workflow counts, recent requests, and orders", async () => {
    const account = makeCustomerAccount(1, "aarav@example.com");
    const profile: CustomerProfile = {
      customer_id: 100,
      name: "Aarav Sharma",
      email: "aarav@example.com",
      created_at: "2026-11-01T10:00:00Z",
    };
    const workflows: CustomerWorkflowListResponse = {
      workflows: [
        {
          thread_id: "thr_1111aaaa",
          workflow_reference: "WF-000101",
          current_stage: "completed",
          workflow_status: "completed",
          needs_information: false,
          started_at: "2026-12-01T10:00:00Z",
          updated_at: "2026-12-01T10:05:00Z",
        },
        {
          thread_id: "thr_2222bbbb",
          workflow_reference: "WF-000102",
          current_stage: "completed",
          workflow_status: "needs_information",
          needs_information: true,
          started_at: "2026-12-02T10:00:00Z",
          updated_at: "2026-12-02T10:05:00Z",
        },
        {
          thread_id: "thr_3333cccc",
          workflow_reference: "WF-000103",
          current_stage: "awaiting_approval",
          workflow_status: "awaiting_approval",
          needs_information: false,
          started_at: "2026-12-03T10:00:00Z",
          updated_at: "2026-12-03T10:05:00Z",
        },
      ],
      limit: 50,
      offset: 0,
    };
    const orders: CustomerOrdersListResponse = {
      orders: [
        {
          order_id: 501,
          status: "delivered",
          currency: "USD",
          total_amount_minor: 14900,
          delivered_at: "2026-11-28T12:00:00Z",
          created_at: "2026-11-25T10:00:00Z",
        },
      ],
      limit: 5,
      offset: 0,
    };

    await loginAsCustomer(account, profile, workflows, orders);
    const user = userEvent.setup();
    renderCustomerApp("/login");

    await user.type(screen.getByLabelText("Email address"), "aarav@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    expect(await screen.findByText("Welcome back, Aarav Sharma")).toBeInTheDocument();
    expect(screen.getByTestId("stat-total")).toHaveTextContent("3");
    expect(screen.getByTestId("stat-in-progress")).toHaveTextContent("1");
    expect(screen.getByTestId("stat-awaiting-response")).toHaveTextContent("1");
    expect(screen.getByTestId("stat-resolved")).toHaveTextContent("1");

    expect(screen.getByText("WF-000101")).toBeInTheDocument();
    expect(screen.getByText("Order #501")).toBeInTheDocument();
    expect(screen.getByText("delivered")).toBeInTheDocument();
  });

  it("handles loading, empty, and error states on requests page", async () => {
    const account = makeCustomerAccount(2, "empty@example.com");
    const loginPayload: LoginResponse = {
      access_token: "token-2",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    let failWorkflows = true;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith("/api/v1/customer/profile")) {
        return jsonResponse(
          {
            customer_id: 200,
            name: "Priya Nair",
            email: "empty@example.com",
            created_at: "2026-11-01T10:00:00Z",
          },
          200,
        );
      }
      if (url.includes("/api/v1/customer/orders")) {
        return jsonResponse({ orders: [], limit: 5, offset: 0 }, 200);
      }
      if (url.includes("/api/v1/customer/workflows")) {
        if (failWorkflows) {
          return jsonResponse({ detail: "Service temporarily unavailable." }, 500);
        }
        return jsonResponse({ workflows: [], limit: 10, offset: 0 }, 200);
      }
      return jsonResponse({}, 404);
    });

    const user = userEvent.setup();
    const { router } = renderCustomerApp("/login");

    await user.type(screen.getByLabelText("Email address"), "empty@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    expect(await screen.findByText("Welcome back, Priya Nair")).toBeInTheDocument();
    await router.navigate("/customer/requests");

    // Error state appears
    expect(await screen.findByText("Unable to load support requests")).toBeInTheDocument();

    // Retry succeeds with empty state
    failWorkflows = false;
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(
      await screen.findByText("You have no support requests yet."),
    ).toBeInTheDocument();
  });

  it("supports pagination on /customer/requests and clears cache on logout", async () => {
    const account = makeCustomerAccount(3, "page@example.com");
    const loginPayload: LoginResponse = {
      access_token: "token-3",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const page1Items = Array.from({ length: 10 }, (_, idx) => ({
      thread_id: `thr_page1_${idx}`,
      workflow_reference: `WF-00020${idx}`,
      current_stage: "completed",
      workflow_status: "completed" as const,
      needs_information: false,
      started_at: "2026-12-01T10:00:00Z",
      updated_at: "2026-12-01T10:05:00Z",
    }));
    const page2Items = [
      {
        thread_id: "thr_page2_0",
        workflow_reference: "WF-000210",
        current_stage: "completed",
        workflow_status: "needs_information" as const,
        needs_information: true,
        started_at: "2026-12-02T10:00:00Z",
        updated_at: "2026-12-02T10:05:00Z",
      },
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) return jsonResponse(loginPayload, 200);
      if (url.endsWith("/api/v1/auth/me")) {
        return new Headers(init?.headers).has("Authorization")
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Authentication required." }, 401);
      }
      if (url.endsWith("/api/v1/customer/profile")) {
        return jsonResponse(
          {
            customer_id: 300,
            name: "Rohan Verma",
            email: "page@example.com",
            created_at: "2026-11-01T10:00:00Z",
          },
          200,
        );
      }
      if (url.includes("/api/v1/customer/orders")) {
        return jsonResponse({ orders: [], limit: 5, offset: 0 }, 200);
      }
      if (url.includes("offset=10")) {
        return jsonResponse({ workflows: page2Items, limit: 10, offset: 10 }, 200);
      }
      if (url.includes("/api/v1/customer/workflows")) {
        return jsonResponse({ workflows: page1Items, limit: 10, offset: 0 }, 200);
      }
      return jsonResponse({}, 404);
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const user = userEvent.setup();
    const { router } = renderCustomerApp("/login", queryClient);

    await user.type(screen.getByLabelText("Email address"), "page@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    expect(await screen.findByText("Welcome back, Rohan Verma")).toBeInTheDocument();
    await router.navigate("/customer/requests");

    expect(await screen.findByRole("button", { name: "Next" })).toBeInTheDocument();
    expect(screen.getByText("WF-000200")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText("WF-000210")).toBeInTheDocument();

    // Logout clears cached customer data
    await user.click(screen.getByRole("button", { name: "Sign Out" }));
    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/login");
    });
    expect(queryClient.getQueryCache().getAll()).toHaveLength(0);
  });

  it("filters currently loaded requests by search and status on /customer/requests", async () => {
    const account = makeCustomerAccount(4, "filter@example.com");
    const profile: CustomerProfile = {
      customer_id: 400,
      name: "Meera Kapoor",
      email: "filter@example.com",
      created_at: "2026-11-01T10:00:00Z",
    };
    const workflows: CustomerWorkflowListResponse = {
      workflows: [
        {
          thread_id: "thr_alpha111",
          workflow_reference: "WF-000301",
          current_stage: "investigate",
          workflow_status: "running",
          needs_information: false,
          started_at: "2026-12-01T10:00:00Z",
          updated_at: "2026-12-01T10:05:00Z",
        },
        {
          thread_id: "thr_beta2222",
          workflow_reference: "WF-000302",
          current_stage: "completed",
          workflow_status: "completed",
          needs_information: false,
          started_at: "2026-12-02T10:00:00Z",
          updated_at: "2026-12-02T10:05:00Z",
        },
      ],
      limit: 10,
      offset: 0,
    };

    await loginAsCustomer(account, profile, workflows, {
      orders: [],
      limit: 5,
      offset: 0,
    });

    const user = userEvent.setup();
    const { router } = renderCustomerApp("/login");

    await user.type(screen.getByLabelText("Email address"), "filter@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    expect(await screen.findByText("Welcome back, Meera Kapoor")).toBeInTheDocument();
    await router.navigate("/customer/requests");

    expect(await screen.findByText("Investigation")).toBeInTheDocument();
    expect(screen.getByText("WF-000301")).toBeInTheDocument();
    expect(screen.getByText("WF-000302")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Search loaded requests"), "beta");
    expect(screen.queryByText("WF-000301")).not.toBeInTheDocument();
    expect(screen.getByText("WF-000302")).toBeInTheDocument();

    await user.selectOptions(
      screen.getByLabelText("Status (loaded page)"),
      "needs_information",
    );
    expect(
      screen.getByText("No requests on this page match your filter."),
    ).toBeInTheDocument();

    await user.click(screen.getAllByRole("button", { name: "Clear filters" })[0]!);
    expect(screen.getByText("WF-000301")).toBeInTheDocument();
    expect(screen.getByText("WF-000302")).toBeInTheDocument();
  });

  it("renders human-readable Escalated label for both escalated and escalation stages", () => {
    expect(getCustomerStageLabel("escalated")).toBe("Escalated");
    expect(getCustomerStageLabel("escalation")).toBe("Escalated");
  });
});
