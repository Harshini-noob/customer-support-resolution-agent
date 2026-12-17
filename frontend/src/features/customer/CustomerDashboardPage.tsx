import {
  ArrowRight,
  CheckCircle2,
  Clock,
  Inbox,
  MessageSquareWarning,
  Package,
  PlusCircle,
} from "lucide-react";
import { Link } from "react-router-dom";
import {
  Badge,
  buttonClassName,
  Card,
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  StatCard,
} from "@/components";
import {
  computeWorkflowCounts,
  formatIsoDate,
  formatMinorCurrency,
  formatWorkflowReference,
  getOrderStatusVariant,
  getWorkflowStatusDisplay,
} from "@/features/customer/customerFormatters";
import {
  useCustomerOrders,
  useCustomerProfile,
  useCustomerWorkflows,
} from "@/features/customer/useCustomerQueries";
import { ApiClientError } from "@/lib/apiClient";
import styles from "./CustomerPages.module.css";

export function CustomerDashboardPage() {
  const profileQuery = useCustomerProfile();
  const workflowsQuery = useCustomerWorkflows({ limit: 50, offset: 0 });
  const ordersQuery = useCustomerOrders({ limit: 5, offset: 0 });

  const workflows = workflowsQuery.data?.workflows ?? [];
  const counts = computeWorkflowCounts(workflows);
  const recentWorkflows = workflows.slice(0, 5);
  const orders = ordersQuery.data?.orders ?? [];

  const workflowsError =
    workflowsQuery.error instanceof ApiClientError ? workflowsQuery.error : null;
  const ordersError =
    ordersQuery.error instanceof ApiClientError ? ordersQuery.error : null;

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Customer Portal"
        title={
          profileQuery.data
            ? `Welcome back, ${profileQuery.data.name}`
            : "Customer Dashboard"
        }
        description="Submit support requests, track active investigations, respond to clarifications, and review your recent orders."
        actions={
          <Link to="/customer/requests/new" className={buttonClassName("primary")}>
            <PlusCircle size={16} aria-hidden="true" />
            <span>New Support Request</span>
          </Link>
        }
      />

      {workflowsError ? (
        <ErrorState
          title="Unable to load support metrics"
          message={workflowsError.message}
          correlationId={workflowsError.correlationId}
          onRetry={() => void workflowsQuery.refetch()}
        />
      ) : (
        <section aria-label="Support request summary" className={styles.summaryGrid}>
          <StatCard
            label="Total Requests"
            value={counts.total}
            hint="In recent loaded history"
            icon={<Inbox size={16} />}
            loading={workflowsQuery.isLoading}
            valueTestId="stat-total"
          />
          <StatCard
            label="In Progress"
            value={counts.inProgress}
            hint="Active or under review"
            icon={<Clock size={16} />}
            tone="accent"
            loading={workflowsQuery.isLoading}
            valueTestId="stat-in-progress"
          />
          <StatCard
            label="Awaiting Response"
            value={counts.awaitingResponse}
            hint="Clarification requested"
            icon={<MessageSquareWarning size={16} />}
            tone="warning"
            loading={workflowsQuery.isLoading}
            valueTestId="stat-awaiting-response"
          />
          <StatCard
            label="Resolved"
            value={counts.resolved}
            hint="Completed workflows"
            icon={<CheckCircle2 size={16} />}
            tone="success"
            loading={workflowsQuery.isLoading}
            valueTestId="stat-resolved"
          />
        </section>
      )}

      <div className={styles.twoCol}>
        <Card
          title="Recent Support Requests"
          subtitle="Your latest support cases and current status."
          actions={
            <Link
              to="/customer/requests"
              className={buttonClassName("ghost", "sm")}
            >
              <span>View all</span>
              <ArrowRight size={14} aria-hidden="true" />
            </Link>
          }
        >
          {workflowsQuery.isLoading ? (
            <LoadingState label="Loading recent requests..." />
          ) : workflowsError ? (
            <ErrorState
              title="Unable to load recent requests"
              message={workflowsError.message}
              correlationId={workflowsError.correlationId}
              onRetry={() => void workflowsQuery.refetch()}
            />
          ) : recentWorkflows.length === 0 ? (
            <EmptyState
              title="You have not submitted any support requests yet."
              description="Need help with an order, refund, or delivery? Start a request and ResolveAI will investigate."
              action={
                <Link
                  to="/customer/requests/new"
                  className={buttonClassName("secondary", "sm")}
                >
                  Create Support Request
                </Link>
              }
            />
          ) : (
            <ul className={styles.list}>
              {recentWorkflows.map((wf) => {
                const statusDisplay = getWorkflowStatusDisplay(wf.workflow_status);
                return (
                  <li key={wf.thread_id} className={styles.listItem}>
                    <div className={styles.itemPrimary}>
                      <span className={styles.itemTitle}>
                        {formatWorkflowReference(
                          wf.workflow_reference,
                          wf.thread_id,
                          "Request #",
                          8,
                        )}
                      </span>
                      <span className={styles.itemMeta}>
                        Updated {formatIsoDate(wf.updated_at)}
                      </span>
                    </div>
                    <div className={styles.itemActions}>
                      <Badge variant={statusDisplay.variant}>
                        {statusDisplay.label}
                      </Badge>
                      <Link
                        to={`/customer/requests/${wf.thread_id}`}
                        className={buttonClassName("secondary", "sm")}
                      >
                        View
                      </Link>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </Card>

        <Card
          title="Recent Orders"
          subtitle="Your 5 most recent orders eligible for support."
        >
          {ordersQuery.isLoading ? (
            <LoadingState label="Loading recent orders..." />
          ) : ordersError ? (
            <ErrorState
              title="Unable to load orders"
              message={ordersError.message}
              correlationId={ordersError.correlationId}
              onRetry={() => void ordersQuery.refetch()}
            />
          ) : orders.length === 0 ? (
            <EmptyState
              icon={<Package size={18} />}
              title="No orders found for your account."
              description="Orders placed with your account will appear here for quick reference."
            />
          ) : (
            <ul className={styles.list}>
              {orders.map((order) => (
                <li key={order.order_id} className={styles.listItem}>
                  <div className={styles.itemPrimary}>
                    <span className={styles.itemTitle}>
                      <Package
                        size={14}
                        aria-hidden="true"
                        className={styles.inlineIcon}
                      />
                      Order #{order.order_id}
                    </span>
                    <span className={styles.itemMeta}>
                      {formatIsoDate(order.created_at)} ·{" "}
                      {formatMinorCurrency(order.total_amount_minor, order.currency)}
                    </span>
                  </div>
                  <Badge variant={getOrderStatusVariant(order.status)}>
                    {order.status}
                  </Badge>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}
