import { createBrowserRouter, Navigate } from "react-router-dom";
import { CustomerLayout } from "@/app/layouts/CustomerLayout";
import { PublicLayout } from "@/app/layouts/PublicLayout";
import { ReviewerLayout } from "@/app/layouts/ReviewerLayout";
import { LoginPage } from "@/features/auth/LoginPage";
import { ProtectedRouteBoundary } from "@/features/auth/ProtectedRouteBoundary";
import { CustomerDashboardPage } from "@/features/customer/CustomerDashboardPage";
import { CustomerNewRequestPage } from "@/features/customer/CustomerNewRequestPage";
import { CustomerRequestDetailPage } from "@/features/customer/CustomerRequestDetailPage";
import { CustomerRequestsPage } from "@/features/customer/CustomerRequestsPage";
import { ReviewerAuditPage } from "@/features/reviewer/ReviewerAuditPage";
import { ReviewerDashboardPage } from "@/features/reviewer/ReviewerDashboardPage";
import { ReviewerEscalationDetailPage } from "@/features/reviewer/ReviewerEscalationDetailPage";
import { ReviewerEscalationsPage } from "@/features/reviewer/ReviewerEscalationsPage";
import { ReviewerQueuePage } from "@/features/reviewer/ReviewerQueuePage";
import { ReviewerWorkflowDetailPage } from "@/features/reviewer/ReviewerWorkflowDetailPage";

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
        element: <CustomerDashboardPage />,
      },
      {
        path: "requests",
        element: <CustomerRequestsPage />,
      },
      {
        path: "requests/new",
        element: <CustomerNewRequestPage />,
      },
      {
        path: "requests/:threadId",
        element: <CustomerRequestDetailPage />,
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
        element: <ReviewerDashboardPage />,
      },
      {
        path: "queue",
        element: <ReviewerQueuePage />,
      },
      {
        path: "escalations",
        element: <ReviewerEscalationsPage />,
      },
      {
        path: "escalations/:escalationId",
        element: <ReviewerEscalationDetailPage />,
      },
      {
        path: "workflows/:threadId",
        element: <ReviewerWorkflowDetailPage />,
      },
      {
        path: "workflows/:threadId/audit",
        element: <ReviewerAuditPage />,
      },
    ],
  },
  {
    path: "*",
    element: <Navigate to="/login" replace />,
  },
]);
