import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { CustomerLayout } from "@/app/layouts/CustomerLayout";
import { PublicLayout } from "@/app/layouts/PublicLayout";
import { ReviewerLayout } from "@/app/layouts/ReviewerLayout";
import { AuthProvider } from "@/features/auth/AuthContext";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";
import { CustomerRequestsPage } from "@/features/customer/CustomerRequestsPage";
import { ReviewerQueuePage } from "@/features/reviewer/ReviewerQueuePage";
import { apiClient } from "@/lib/apiClient";
import type { AuthenticatedAccount, LoginResponse } from "@/types/api";

function makeAccount(role: "customer" | "reviewer"): AuthenticatedAccount {
  return role === "customer"
    ? {
        account_id: 1,
        email: "customer@example.com",
        role: "customer",
        customer_id: 101,
        reviewer_id: null,
        reviewer_role: null,
        is_active: true,
      }
    : {
        account_id: 2,
        email: "reviewer@example.com",
        role: "reviewer",
        customer_id: null,
        reviewer_id: "rev_01",
        reviewer_role: "support_supervisor",
        is_active: true,
      };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function renderAuthApp(initialPath = "/login", queryClient?: QueryClient) {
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
          { index: true, element: <CustomerRequestsPage /> },
          { path: "requests", element: <CustomerRequestsPage /> },
        ],
      },
      {
        path: "/reviewer",
        element: (
          <ProtectedRouteBoundary requiredRole="reviewer">
            <ReviewerLayout />
          </ProtectedRouteBoundary>
        ),
        children: [
          { index: true, element: <ReviewerQueuePage /> },
          { path: "queue", element: <ReviewerQueuePage /> },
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

describe("Frontend Authentication Integration", () => {
  it("redirects unauthenticated users from protected routes to /login", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (String(input).endsWith("/api/v1/auth/me")) {
        return jsonResponse({ detail: "Authentication required." }, 401);
      }
      return jsonResponse({}, 404);
    });

    const { router } = renderAuthApp("/customer/requests");
    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/login");
    });

    const revApp = renderAuthApp("/reviewer/queue");
    await waitFor(() => {
      expect(revApp.router.state.location.pathname).toBe("/login");
    });
  });

  it("restores session on refresh via HttpOnly cookie /me and clears on subsequent 401", async () => {
    const account = makeAccount("customer");
    let meAuthed = true;
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/me")) {
        return meAuthed
          ? jsonResponse(account, 200)
          : jsonResponse({ detail: "Token expired." }, 401);
      }
      if (url.includes("/api/v1/customer/workflows")) {
        return jsonResponse({ detail: "Token expired." }, 401);
      }
      return jsonResponse({}, 404);
    });

    const { router } = renderAuthApp("/customer");
    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/customer");
    });
    expect(await screen.findByText("My Support Requests")).toBeInTheDocument();
    expect(fetchSpy.mock.calls[0]?.[0]).toBe("/api/v1/auth/me");
    expect((fetchSpy.mock.calls[0]?.[1] as RequestInit | undefined)?.credentials).toBe(
      "same-origin",
    );
    expect(localStorage.length).toBe(0);
    expect(sessionStorage.length).toBe(0);
    expect(document.cookie).toBe("");

    // Expired cookie returning 401 on a protected request clears the restored session
    meAuthed = false;
    await expect(apiClient.get("/api/v1/customer/workflows")).rejects.toMatchObject({
      status: 401,
    });
    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/login");
    });
  });

  it("completes customer login via /login and /me without persisting token", async () => {
    const account = makeAccount("customer");
    const loginPayload: LoginResponse = {
      access_token: "jwt-customer-token-123",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ detail: "Authentication required." }, 401))
      .mockResolvedValueOnce(jsonResponse(loginPayload, 200))
      .mockResolvedValueOnce(jsonResponse(account, 200))
      .mockResolvedValueOnce(jsonResponse({ workflows: [], limit: 10, offset: 0 }, 200));

    const user = userEvent.setup();
    const { router } = renderAuthApp("/login");

    await user.type(screen.getByLabelText("Email address"), "customer@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/customer");
    });
    expect(await screen.findByText("My Support Requests")).toBeInTheDocument();
    expect(fetchSpy.mock.calls[0]?.[0]).toBe("/api/v1/auth/me");
    expect(fetchSpy.mock.calls[1]?.[0]).toBe("/api/v1/auth/login");
    expect(fetchSpy.mock.calls[2]?.[0]).toBe("/api/v1/auth/me");

    // Token must not be persisted in browser storage
    expect(localStorage.length).toBe(0);
    expect(sessionStorage.length).toBe(0);
    expect(document.cookie).toBe("");
  });

  it("completes reviewer login and navigates to /reviewer", async () => {
    const account = makeAccount("reviewer");
    const loginPayload: LoginResponse = {
      access_token: "jwt-reviewer-token-456",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ detail: "Authentication required." }, 401))
      .mockResolvedValueOnce(jsonResponse(loginPayload, 200))
      .mockResolvedValueOnce(jsonResponse(account, 200));

    const user = userEvent.setup();
    const { router } = renderAuthApp("/login");

    await user.type(screen.getByLabelText("Email address"), "reviewer@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/reviewer");
    });
    expect(await screen.findByRole("heading", { name: "Approval Queue" })).toBeInTheDocument();
  });

  it("shows generic error on invalid credentials (401)", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ detail: "Authentication required." }, 401))
      .mockResolvedValueOnce(jsonResponse({ detail: "Invalid email or password." }, 401));

    const user = userEvent.setup();
    const { router } = renderAuthApp("/login");

    await user.type(screen.getByLabelText("Email address"), "bad@example.com");
    await user.type(screen.getByLabelText("Password"), "WrongPass!1");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    await waitFor(() => {
      expect(screen.getByText("Invalid email or password.")).toBeInTheDocument();
    });
    expect(router.state.location.pathname).toBe("/login");
  });

  it("clears token and stays on /login when /me fails after login", async () => {
    const account = makeAccount("customer");
    const loginPayload: LoginResponse = {
      access_token: "jwt-ephemeral-token",
      token_type: "bearer",
      expires_in: 1800,
      expires_at: "2026-12-05T18:00:00Z",
      account,
    };

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ detail: "Authentication required." }, 401))
      .mockResolvedValueOnce(jsonResponse(loginPayload, 200))
      .mockResolvedValueOnce(jsonResponse({ detail: "Account disabled." }, 401));

    const user = userEvent.setup();
    const { router } = renderAuthApp("/login");

    await user.type(screen.getByLabelText("Email address"), "customer@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    await waitFor(() => {
      expect(screen.getByText("Invalid email or password.")).toBeInTheDocument();
    });
    expect(router.state.location.pathname).toBe("/login");

    // Verify in-memory token was cleared: subsequent request has no Authorization header
    const probeSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({}, 200));
    await apiClient.get("/api/v1/health");
    const headers = probeSpy.mock.calls[0]?.[1]?.headers as Headers;
    expect(headers.get("Authorization")).toBeNull();
  });

  it("blocks customer from accessing reviewer routes and reviewer from customer routes", async () => {
    const custAccount = makeAccount("customer");
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ detail: "Authentication required." }, 401))
      .mockResolvedValueOnce(
        jsonResponse({
          access_token: "jwt-cust",
          token_type: "bearer",
          expires_in: 1800,
          expires_at: "2026-12-05T18:00:00Z",
          account: custAccount,
        }),
      )
      .mockResolvedValueOnce(jsonResponse(custAccount, 200));

    const user = userEvent.setup();
    const custApp = renderAuthApp("/login");
    await user.type(screen.getByLabelText("Email address"), "customer@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    await waitFor(() => {
      expect(custApp.router.state.location.pathname).toBe("/customer");
    });

    await custApp.router.navigate("/reviewer/queue");
    expect(await screen.findByText("Access denied (403)")).toBeInTheDocument();
    expect(screen.queryByText("Reviewer Approval Queue")).not.toBeInTheDocument();

    // Return to customer workspace, then sign out and test reviewer -> customer block
    // Workspace link is a single interactive element (no <button> nested in <a>).
    const workspaceLink = screen.getByRole("link", { name: "Go to your workspace" });
    expect(workspaceLink).toHaveAttribute("href", "/customer");
    expect(workspaceLink.querySelector("button")).toBeNull();
    await user.click(workspaceLink);
    expect(await screen.findByText("My Support Requests")).toBeInTheDocument();

    // Now test reviewer blocked from customer route
    const revAccount = makeAccount("reviewer");
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ status: "logged_out" }, 200))
      .mockResolvedValueOnce(
        jsonResponse({
          access_token: "jwt-rev",
          token_type: "bearer",
          expires_in: 1800,
          expires_at: "2026-12-05T18:00:00Z",
          account: revAccount,
        }),
      )
      .mockResolvedValueOnce(jsonResponse(revAccount, 200));

    await user.click(screen.getByRole("button", { name: "Sign Out" }));
    await waitFor(() => {
      expect(custApp.router.state.location.pathname).toBe("/login");
    });
    await user.type(screen.getByLabelText("Email address"), "reviewer@example.com");
    await user.type(screen.getByLabelText("Password"), "RevPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    await waitFor(() => {
      expect(custApp.router.state.location.pathname).toBe("/reviewer");
    });

    await custApp.router.navigate("/customer/requests");
    await waitFor(() => {
      expect(screen.getByText("Access denied (403)")).toBeInTheDocument();
    });
    expect(screen.queryByText("Support Requests")).not.toBeInTheDocument();
  });

  it("clears token, account state, and TanStack Query cache on logout", async () => {
    const account = makeAccount("customer");
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    queryClient.setQueryData(["customer", "orders"], [{ order_id: 1 }]);

    const fetchSpy = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ detail: "Authentication required." }, 401))
      .mockResolvedValueOnce(
        jsonResponse({
          access_token: "jwt-cust-logout",
          token_type: "bearer",
          expires_in: 1800,
          expires_at: "2026-12-05T18:00:00Z",
          account,
        }),
      )
      .mockResolvedValueOnce(jsonResponse(account, 200))
      .mockResolvedValueOnce(jsonResponse({ status: "logged_out" }, 200));

    const user = userEvent.setup();
    const { router } = renderAuthApp("/login", queryClient);

    await user.type(screen.getByLabelText("Email address"), "customer@example.com");
    await user.type(screen.getByLabelText("Password"), "ValidPass!123");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/customer");
    });
    expect(await screen.findByText("My Support Requests")).toBeInTheDocument();

    // Re-seed user-scoped cache while logged in
    queryClient.setQueryData(["customer", "orders"], [{ order_id: 99 }]);
    expect(queryClient.getQueryData(["customer", "orders"])).toEqual([{ order_id: 99 }]);

    await user.click(screen.getByRole("button", { name: "Sign Out" }));

    await waitFor(() => {
      expect(router.state.location.pathname).toBe("/login");
    });
    expect(fetchSpy.mock.calls.some(([u]) => String(u).endsWith("/api/v1/auth/logout"))).toBe(
      true,
    );
    expect(queryClient.getQueryData(["customer", "orders"])).toBeUndefined();

    const probeSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({}, 200));
    await apiClient.get("/api/v1/health");
    const headers = probeSpy.mock.calls[0]?.[1]?.headers as Headers;
    expect(headers.get("Authorization")).toBeNull();
  });
});
