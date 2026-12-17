import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { CustomerLayout } from "@/app/layouts/CustomerLayout";
import { ReviewerLayout } from "@/app/layouts/ReviewerLayout";
import { AuthProvider } from "@/features/auth/AuthContext";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";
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

function renderWithAuthRoutes(initialEntry: string) {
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
          { index: true, element: <div>Customer Dashboard Body</div> },
          { path: "requests", element: <div>Customer Requests Body</div> },
          { path: "requests/new", element: <div>Customer New Request Body</div> },
          { path: "requests/:threadId", element: <div>Customer Request Detail Body</div> },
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
          { index: true, element: <div>Reviewer Dashboard Body</div> },
          { path: "queue", element: <div>Reviewer Queue Body</div> },
          { path: "workflows/:threadId", element: <div>Reviewer Workflow Body</div> },
          { path: "workflows/:threadId/audit", element: <div>Reviewer Audit Body</div> },
        ],
      },
    ],
    { initialEntries: [initialEntry] },
  );

  render(
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <RouterProvider router={router} />
      </AuthProvider>
    </QueryClientProvider>,
  );

  return { router };
}

async function signInAs(role: "customer" | "reviewer", targetPath: string) {
  const user = userEvent.setup();
  const account = makeAccount(role);
  const loginPayload: LoginResponse = {
    access_token: `${role}-jwt`,
    token_type: "bearer",
    expires_in: 3600,
    expires_at: "2099-01-01T00:00:00Z",
    account,
  };

  vi.spyOn(apiClient, "post").mockResolvedValueOnce(loginPayload);
  vi.spyOn(apiClient, "get")
    .mockRejectedValueOnce(new Error("Unauthenticated"))
    .mockResolvedValueOnce(account);

  renderWithAuthRoutes(targetPath);

  await user.type(await screen.findByLabelText("Email address"), account.email);
  await user.type(screen.getByLabelText("Password"), "secret-pass");
  await user.click(screen.getByRole("button", { name: "Sign In" }));

  return { user, account };
}

describe("AppShell & Workspace Navigation", () => {
  it("renders customer navigation, highlights active route, and never exposes reviewer nav", async () => {
    const { user } = await signInAs("customer", "/customer");

    await waitFor(() => {
      expect(screen.getByText("Customer Dashboard Body")).toBeInTheDocument();
    });

    const nav = screen.getByRole("navigation", { name: "Customer navigation" });
    expect(nav).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Dashboard" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(screen.getByRole("link", { name: "My Requests" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "New Request" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Approval Queue" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: "My Requests" }));
    await waitFor(() => {
      expect(screen.getByText("Customer Requests Body")).toBeInTheDocument();
    });
    expect(screen.getByRole("link", { name: "My Requests" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  });

  it("renders reviewer navigation, workflow breadcrumbs, and never exposes customer nav", async () => {
    await signInAs("reviewer", "/reviewer/workflows/wf-99/audit");

    await waitFor(() => {
      expect(screen.getByText("Reviewer Audit Body")).toBeInTheDocument();
    });

    const nav = screen.getByRole("navigation", { name: "Reviewer navigation" });
    expect(nav).toBeInTheDocument();
    expect(within(nav).getByRole("link", { name: "Dashboard" })).toBeInTheDocument();
    expect(
      within(nav).getByRole("link", { name: "Approval Queue" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "My Requests" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "New Request" })).not.toBeInTheDocument();

    const breadcrumb = screen.getByRole("navigation", { name: "Breadcrumb" });
    expect(breadcrumb).toHaveTextContent("Reviewer Operations");
    expect(breadcrumb).toHaveTextContent("Approval Queue");
    expect(breadcrumb).toHaveTextContent("Workflow Review");
    expect(breadcrumb).toHaveTextContent("Audit History");
  });

  it("supports collapsible desktop sidebar, mobile drawer open/close, Escape dismissal, and sign-out", async () => {
    const { user } = await signInAs("customer", "/customer");

    await waitFor(() => {
      expect(screen.getByText("Customer Dashboard Body")).toBeInTheDocument();
    });

    // Desktop sidebar collapse/expand
    const collapseBtn = screen.getByRole("button", { name: "Collapse sidebar" });
    expect(collapseBtn).toHaveAttribute("aria-expanded", "true");
    await user.click(collapseBtn);
    const expandBtn = screen.getByRole("button", { name: "Expand sidebar" });
    expect(expandBtn).toHaveAttribute("aria-expanded", "false");
    await user.click(expandBtn);
    expect(screen.getByRole("button", { name: "Collapse sidebar" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );

    // Mobile drawer open + Escape close
    const menuBtn = screen.getByRole("button", { name: "Open navigation menu" });
    expect(menuBtn).toHaveAttribute("aria-expanded", "false");
    expect(menuBtn).toHaveAttribute("aria-controls");
    await user.click(menuBtn);
    expect(menuBtn).toHaveAttribute("aria-expanded", "true");

    await user.keyboard("{Escape}");
    expect(menuBtn).toHaveAttribute("aria-expanded", "false");

    // Mobile drawer open + close button
    await user.click(menuBtn);
    expect(menuBtn).toHaveAttribute("aria-expanded", "true");
    await user.click(screen.getByRole("button", { name: "Close navigation menu" }));
    expect(menuBtn).toHaveAttribute("aria-expanded", "false");

    // Sign out clears session and returns to login
    await user.click(screen.getByRole("button", { name: "Sign Out" }));
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Sign In" })).toBeInTheDocument();
    });
  });
});
