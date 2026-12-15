import {
  AlertTriangle,
  ClipboardCheck,
  LayoutDashboard,
  ListChecks,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "@/features/auth/AuthContext";
import {
  AppShell,
  type AppShellBreadcrumb,
  type AppShellNavItem,
} from "./AppShell";

const REVIEWER_NAV_ITEMS: readonly AppShellNavItem[] = [
  {
    to: "/reviewer",
    label: "Dashboard",
    icon: <LayoutDashboard size={18} />,
    end: true,
  },
  {
    to: "/reviewer/queue",
    label: "Approval Queue",
    icon: <ListChecks size={18} />,
  },
  {
    to: "/reviewer/escalations",
    label: "Escalations",
    icon: <AlertTriangle size={18} />,
  },
];

function resolveReviewerBreadcrumbs(
  pathname: string,
): readonly AppShellBreadcrumb[] {
  const base: AppShellBreadcrumb = {
    label: "Reviewer Operations",
    to: "/reviewer",
  };
  if (pathname === "/reviewer" || pathname === "/reviewer/") {
    return [base, { label: "Dashboard" }];
  }
  if (pathname === "/reviewer/queue") {
    return [base, { label: "Approval Queue" }];
  }
  if (pathname === "/reviewer/escalations") {
    return [base, { label: "Escalations" }];
  }
  if (pathname.startsWith("/reviewer/escalations/")) {
    return [
      base,
      { label: "Escalations", to: "/reviewer/escalations" },
      { label: "Escalation Detail" },
    ];
  }
  if (pathname.startsWith("/reviewer/workflows/") && pathname.endsWith("/audit")) {
    const threadPath = pathname.slice(0, -"/audit".length);
    return [
      base,
      { label: "Approval Queue", to: "/reviewer/queue" },
      { label: "Workflow Review", to: threadPath },
      { label: "Audit History" },
    ];
  }
  if (pathname.startsWith("/reviewer/workflows/")) {
    return [
      base,
      { label: "Approval Queue", to: "/reviewer/queue" },
      { label: "Workflow Review" },
    ];
  }
  return [base];
}

export function ReviewerLayout() {
  const { account, logout } = useAuth();
  const navigate = useNavigate();

  function handleLogout() {
    logout();
    navigate("/login", { replace: true });
  }

  return (
    <AppShell
      brandHomeTo="/reviewer"
      brandIcon={<ClipboardCheck size={18} />}
      workspaceLabel="Reviewer Operations"
      workspaceBadgeVariant="warning"
      navItems={REVIEWER_NAV_ITEMS}
      navAriaLabel="Reviewer navigation"
      resolveBreadcrumbs={resolveReviewerBreadcrumbs}
      accountEmail={account?.email}
      onSignOut={handleLogout}
    />
  );
}
