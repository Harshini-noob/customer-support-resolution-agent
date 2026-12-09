import {
  Inbox,
  LayoutDashboard,
  LifeBuoy,
  PlusCircle,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "@/features/auth/AuthContext";
import {
  AppShell,
  type AppShellBreadcrumb,
  type AppShellNavItem,
} from "./AppShell";

const CUSTOMER_NAV_ITEMS: readonly AppShellNavItem[] = [
  {
    to: "/customer",
    label: "Dashboard",
    icon: <LayoutDashboard size={18} />,
    end: true,
  },
  {
    to: "/customer/requests",
    label: "My Requests",
    icon: <Inbox size={18} />,
    end: true,
  },
  {
    to: "/customer/requests/new",
    label: "New Request",
    icon: <PlusCircle size={18} />,
  },
];

function resolveCustomerBreadcrumbs(
  pathname: string,
): readonly AppShellBreadcrumb[] {
  const base: AppShellBreadcrumb = { label: "Customer Portal", to: "/customer" };
  if (pathname === "/customer" || pathname === "/customer/") {
    return [base, { label: "Dashboard" }];
  }
  if (pathname === "/customer/requests") {
    return [base, { label: "My Requests" }];
  }
  if (pathname === "/customer/requests/new") {
    return [
      base,
      { label: "My Requests", to: "/customer/requests" },
      { label: "New Request" },
    ];
  }
  if (pathname.startsWith("/customer/requests/")) {
    return [
      base,
      { label: "My Requests", to: "/customer/requests" },
      { label: "Request Details" },
    ];
  }
  return [base];
}

export function CustomerLayout() {
  const { account, logout } = useAuth();
  const navigate = useNavigate();

  function handleLogout() {
    logout();
    navigate("/login", { replace: true });
  }

  return (
    <AppShell
      brandHomeTo="/customer"
      brandIcon={<LifeBuoy size={18} />}
      workspaceLabel="Customer Portal"
      workspaceBadgeVariant="info"
      navItems={CUSTOMER_NAV_ITEMS}
      navAriaLabel="Customer navigation"
      resolveBreadcrumbs={resolveCustomerBreadcrumbs}
      accountEmail={account?.email}
      onSignOut={handleLogout}
    />
  );
}
