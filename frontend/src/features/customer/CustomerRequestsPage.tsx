import { Plus } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Button, Card, ErrorState, LoadingState } from "@/components";
import {
  formatIsoDate,
  getWorkflowStatusDisplay,
} from "@/features/customer/customerFormatters";
import { useCustomerWorkflows } from "@/features/customer/useCustomerQueries";
import { ApiClientError } from "@/lib/apiClient";
import styles from "./CustomerPages.module.css";

const PAGE_SIZE = 10;

export function CustomerRequestsPage() {
  const [page, setPage] = useState(0);
  const offset = page * PAGE_SIZE;

  const workflowsQuery = useCustomerWorkflows({
    limit: PAGE_SIZE,
    offset,
  });

  const workflows = workflowsQuery.data?.workflows ?? [];
  const hasPrevious = page > 0;
  const hasNext = workflows.length === PAGE_SIZE;

  const error =
    workflowsQuery.error instanceof ApiClientError ? workflowsQuery.error : null;

  return (
    <Card
      title="My Support Requests"
      subtitle="All support workflows associated with your account."
      actions={
        <Link to="/customer/requests/new">
          <Button variant="primary" size="sm">
            <Plus size={15} aria-hidden="true" />
            <span>New Support Request</span>
          </Button>
        </Link>
      }
    >
      {workflowsQuery.isLoading ? (
        <LoadingState label="Loading your support requests..." />
      ) : error ? (
        <ErrorState
          title="Unable to load support requests"
          message={error.message}
          correlationId={error.correlationId}
          onRetry={() => void workflowsQuery.refetch()}
        />
      ) : workflows.length === 0 ? (
        <div className={styles.emptyState}>
          <p style={{ margin: 0 }}>
            {page === 0
              ? "You have no support requests yet."
              : "No more support requests on this page."}
          </p>
          {page === 0 ? (
            <Link to="/customer/requests/new">
              <Button variant="primary" size="sm">
                Create Support Request
              </Button>
            </Link>
          ) : (
            <Button
              variant="secondary"
              size="sm"
              onClick={() => setPage((p) => Math.max(0, p - 1))}
            >
              Previous Page
            </Button>
          )}
        </div>
      ) : (
        <>
          <ul className={styles.list}>
            {workflows.map((wf) => {
              const statusDisplay = getWorkflowStatusDisplay(wf.workflow_status);
              return (
                <li key={wf.thread_id} className={styles.listItem}>
                  <div className={styles.itemPrimary}>
                    <span className={styles.itemTitle}>
                      Request #{wf.thread_id}
                    </span>
                    <span className={styles.itemMeta}>
                      Stage: {wf.current_stage} · Started{" "}
                      {formatIsoDate(wf.started_at)} · Updated{" "}
                      {formatIsoDate(wf.updated_at)}
                    </span>
                  </div>
                  <div className={styles.itemActions}>
                    <Badge variant={statusDisplay.variant}>
                      {statusDisplay.label}
                    </Badge>
                    <Link to={`/customer/requests/${wf.thread_id}`}>
                      <Button variant="secondary" size="sm">
                        View Details
                      </Button>
                    </Link>
                  </div>
                </li>
              );
            })}
          </ul>

          <div className={styles.paginationBar}>
            <span>Page {page + 1}</span>
            <div className={styles.paginationButtons}>
              <Button
                variant="secondary"
                size="sm"
                disabled={!hasPrevious}
                onClick={() => setPage((p) => Math.max(0, p - 1))}
              >
                Previous
              </Button>
              <Button
                variant="secondary"
                size="sm"
                disabled={!hasNext}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </Button>
            </div>
          </div>
        </>
      )}
    </Card>
  );
}
