import { lazy, Suspense, type ComponentType, type LazyExoticComponent } from "react";
import { createBrowserRouter, Navigate } from "react-router-dom";
import { CustomerLayout } from "@/app/layouts/CustomerLayout";
import { PublicLayout } from "@/app/layouts/PublicLayout";
import { ReviewerLayout } from "@/app/layouts/ReviewerLayout";
import { LoadingState } from "@/components";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";

// Route-level code splitting: workspace pages are loaded on demand so the
// login screen does not pay for the customer and reviewer feature code.
const CustomerDashboardPage = lazy(() =>
  import("@/features/customer/CustomerDashboardPage").then((m) => ({
    default: m.CustomerDashboardPage,
  })),
);
const CustomerNewRequestPage = lazy(() =>
  import("@/features/customer/CustomerNewRequestPage").then((m) => ({
    default: m.CustomerNewRequestPage,
  })),
);
const CustomerRequestDetailPage = lazy(() =>
  import("@/features/customer/CustomerRequestDetailPage").then((m) => ({
    default: m.CustomerRequestDetailPage,
  })),
);
const CustomerRequestsPage = lazy(() =>
  import("@/features/customer/CustomerRequestsPage").then((m) => ({
    default: m.CustomerRequestsPage,
  })),
);
const ReviewerAuditPage = lazy(() =>
  import("@/features/reviewer/ReviewerAuditPage").then((m) => ({
    default: m.ReviewerAuditPage,
  })),
);
const ReviewerDashboardPage = lazy(() =>
  import("@/features/reviewer/ReviewerDashboardPage").then((m) => ({
    default: m.ReviewerDashboardPage,
  })),
);
const ReviewerEscalationDetailPage = lazy(() =>
  import("@/features/reviewer/ReviewerEscalationDetailPage").then((m) => ({
    default: m.ReviewerEscalationDetailPage,
  })),
);
const ReviewerEscalationsPage = lazy(() =>
  import("@/features/reviewer/ReviewerEscalationsPage").then((m) => ({
    default: m.ReviewerEscalationsPage,
  })),
);
const ReviewerQueuePage = lazy(() =>
  import("@/features/reviewer/ReviewerQueuePage").then((m) => ({
    default: m.ReviewerQueuePage,
  })),
);
const ReviewerWorkflowDetailPage = lazy(() =>
  import("@/features/reviewer/ReviewerWorkflowDetailPage").then((m) => ({
    default: m.ReviewerWorkflowDetailPage,
  })),
);

function page(Component: LazyExoticComponent<ComponentType>) {
  return (
    <Suspense fallback={<LoadingState label="Loading page..." />}>
      <Component />
    </Suspense>
  );
}

export const router = createBrowserRouter([
  {
    path: "/",
    element: <Navigate to="/login" replace />,
  },
  {
    element: <PublicLayout />,
    children: [
      {
        path: "/login",
        element: <LoginPage />,
      },
    ],
  },
  {
    path: "/customer",
    element: (
      <ProtectedRouteBoundary requiredRole="customer">
        <CustomerLayout />
      </ProtectedRouteBoundary>
    ),
    children: [
      {
        index: true,
        element: page(CustomerDashboardPage),
      },
      {
        path: "requests",
        element: page(CustomerRequestsPage),
      },
      {
        path: "requests/new",
        element: page(CustomerNewRequestPage),
      },
      {
        path: "requests/:threadId",
        element: page(CustomerRequestDetailPage),
      },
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
      {
        index: true,
        element: page(ReviewerDashboardPage),
      },
      {
        path: "queue",
        element: page(ReviewerQueuePage),
      },
      {
        path: "escalations",
        element: page(ReviewerEscalationsPage),
      },
      {
        path: "escalations/:escalationId",
        element: page(ReviewerEscalationDetailPage),
      },
      {
        path: "workflows/:threadId",
        element: page(ReviewerWorkflowDetailPage),
      },
      {
        path: "workflows/:threadId/audit",
        element: page(ReviewerAuditPage),
      },
    ],
  },
  {
    path: "*",
    element: <Navigate to="/login" replace />,
  },
]);
