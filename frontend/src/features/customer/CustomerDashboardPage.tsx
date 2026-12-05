import { ArrowRight, Package, Plus } from "lucide-react";
import { Link } from "react-router-dom";
import { Badge, Button, Card, ErrorState, LoadingState } from "@/components";
import {
  computeWorkflowCounts,
  formatIsoDate,
  formatMinorCurrency,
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

  const profileError =
    profileQuery.error instanceof ApiClientError ? profileQuery.error : null;
  const workflowsError =
    workflowsQuery.error instanceof ApiClientError ? workflowsQuery.error : null;
  const ordersError =
    ordersQuery.error instanceof ApiClientError ? ordersQuery.error : null;

  return (
    <div className={styles.stack}>
      <Card>
        <div className={styles.welcomeBanner}>
          <div>
            {profileQuery.isLoading ? (
              <LoadingState label="Loading your profile..." />
            ) : profileError ? (
              <ErrorState
                title="Unable to load profile"
                message={profileError.message}
                correlationId={profileError.correlationId}
                onRetry={() => void profileQuery.refetch()}
              />
            ) : (
              <>
                <h1 className={styles.welcomeTitle}>
                  Welcome back, {profileQuery.data?.name ?? "Customer"}
                </h1>
                <p className={styles.welcomeSubtitle}>
                  Submit support requests, track resolution progress, and review your
                  recent orders.
                </p>
              </>
            )}
          </div>
          <Link to="/customer/requests/new">
            <Button variant="primary">
              <Plus size={16} aria-hidden="true" />
              <span>Create Support Request</span>
            </Button>
          </Link>
        </div>
      </Card>

      <section aria-label="Support request summary" className={styles.summaryGrid}>
        <div className={styles.statCard}>
          <p className={styles.statLabel}>Total Requests</p>
          <p className={styles.statValue} data-testid="stat-total">
            {workflowsQuery.isLoading ? "—" : counts.total}
          </p>
        </div>
        <div className={styles.statCard}>
          <p className={styles.statLabel}>In Progress</p>
          <p className={styles.statValue} data-testid="stat-in-progress">
            {workflowsQuery.isLoading ? "—" : counts.inProgress}
          </p>
        </div>
        <div className={styles.statCard}>
          <p className={styles.statLabel}>Awaiting Your Response</p>
          <p className={styles.statValue} data-testid="stat-awaiting-response">
            {workflowsQuery.isLoading ? "—" : counts.awaitingResponse}
          </p>
        </div>
        <div className={styles.statCard}>
          <p className={styles.statLabel}>Resolved</p>
          <p className={styles.statValue} data-testid="stat-resolved">
            {workflowsQuery.isLoading ? "—" : counts.resolved}
          </p>
        </div>
      </section>

      <div className={styles.twoCol}>
        <Card
          title="Recent Support Requests"
          subtitle="Latest support workflows and resolution status."
          actions={
            <Link to="/customer/requests">
              <Button variant="ghost" size="sm">
                <span>View all</span>
                <ArrowRight size={14} aria-hidden="true" />
              </Button>
            </Link>
          }
        >
          {workflowsQuery.isLoading ? (
            <LoadingState label="Loading recent requests..." />
          ) : workflowsError ? (
            <ErrorState
              title="Unable to load support requests"
              message={workflowsError.message}
              correlationId={workflowsError.correlationId}
              onRetry={() => void workflowsQuery.refetch()}
            />
          ) : recentWorkflows.length === 0 ? (
            <div className={styles.emptyState}>
              <p style={{ margin: 0 }}>You have not submitted any support requests yet.</p>
              <Link to="/customer/requests/new">
                <Button variant="secondary" size="sm">
                  Create Support Request
                </Button>
              </Link>
            </div>
          ) : (
            <ul className={styles.list}>
              {recentWorkflows.map((wf) => {
                const statusDisplay = getWorkflowStatusDisplay(wf.workflow_status);
                return (
                  <li key={wf.thread_id} className={styles.listItem}>
                    <div className={styles.itemPrimary}>
                      <span className={styles.itemTitle}>
                        Request #{wf.thread_id.slice(0, 8)}
                      </span>
                      <span className={styles.itemMeta}>
                        Updated {formatIsoDate(wf.updated_at)}
                      </span>
                    </div>
                    <div className={styles.itemActions}>
                      <Badge variant={statusDisplay.variant}>
                        {statusDisplay.label}
                      </Badge>
                      <Link to={`/customer/requests/${wf.thread_id}`}>
                        <Button variant="secondary" size="sm">
                          View
                        </Button>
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
          subtitle="Your most recent orders eligible for support."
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
            <div className={styles.emptyState}>
              <p style={{ margin: 0 }}>No orders found for your account.</p>
            </div>
          ) : (
            <ul className={styles.list}>
              {orders.map((order) => (
                <li key={order.order_id} className={styles.listItem}>
                  <div className={styles.itemPrimary}>
                    <span className={styles.itemTitle}>
                      <Package
                        size={14}
                        aria-hidden="true"
                        style={{ marginRight: "0.35rem", verticalAlign: "middle" }}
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
