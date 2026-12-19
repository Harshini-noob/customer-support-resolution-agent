import { PlusCircle } from "lucide-react";
import { useId, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  Badge,
  Button,
  buttonClassName,
  Card,
  DataTable,
  EmptyState,
  ErrorState,
  Input,
  LoadingState,
  PageHeader,
  type DataTableColumn,
} from "@/components";
import {
  formatIsoDate,
  formatWorkflowReference,
  getCustomerStageLabel,
  getWorkflowStatusDisplay,
} from "@/features/customer/customerFormatters";
import { useCustomerWorkflows } from "@/features/customer/useCustomerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type { CustomerWorkflowSummary, WorkflowStatus } from "@/types/api";
import styles from "./CustomerPages.module.css";

const PAGE_SIZE = 10;

export function CustomerRequestsPage() {
  const statusSelectId = useId();
  const [page, setPage] = useState(0);
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<WorkflowStatus | "">("");

  const offset = page * PAGE_SIZE;

  const workflowsQuery = useCustomerWorkflows({
    limit: PAGE_SIZE,
    offset,
  });

  const items = workflowsQuery.data?.workflows ?? [];
  const hasPrevious = page > 0;
  const hasNext = items.length === PAGE_SIZE;
  const error =
    workflowsQuery.error instanceof ApiClientError ? workflowsQuery.error : null;

  const filteredItems = useMemo(() => {
    const normalizedQuery = searchQuery.trim().toLowerCase();
    return items.filter((wf) => {
      if (statusFilter && wf.workflow_status !== statusFilter) {
        return false;
      }
      if (!normalizedQuery) {
        return true;
      }
      const displayRef = formatWorkflowReference(
        wf.workflow_reference,
        wf.thread_id,
        "Request #",
      ).toLowerCase();
      const stageLabel = getCustomerStageLabel(wf.current_stage).toLowerCase();
      const statusLabel = getWorkflowStatusDisplay(wf.workflow_status).label.toLowerCase();
      return (
        displayRef.includes(normalizedQuery) ||
        wf.thread_id.toLowerCase().includes(normalizedQuery) ||
        stageLabel.includes(normalizedQuery) ||
        statusLabel.includes(normalizedQuery)
      );
    });
  }, [items, searchQuery, statusFilter]);

  const hasActiveLocalFilter =
    searchQuery.trim().length > 0 || statusFilter !== "";

  const columns: DataTableColumn<CustomerWorkflowSummary>[] = [
    {
      key: "request",
      header: "Request",
      render: (wf) => (
        <div className={styles.itemPrimary}>
          <span className={styles.itemTitle}>
            {formatWorkflowReference(wf.workflow_reference, wf.thread_id, "Request #")}
          </span>
          <span className={styles.itemMeta}>
            Started {formatIsoDate(wf.started_at)}
          </span>
        </div>
      ),
    },
    {
      key: "stage",
      header: "Current Stage",
      render: (wf) => getCustomerStageLabel(wf.current_stage),
    },
    {
      key: "status",
      header: "Status",
      render: (wf) => {
        const statusDisplay = getWorkflowStatusDisplay(wf.workflow_status);
        return (
          <Badge variant={statusDisplay.variant}>{statusDisplay.label}</Badge>
        );
      },
    },
    {
      key: "created",
      header: "Created",
      tabular: true,
      render: (wf) => formatIsoDate(wf.started_at),
    },
    {
      key: "updated",
      header: "Updated",
      tabular: true,
      render: (wf) => formatIsoDate(wf.updated_at),
    },
  ];

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Customer Portal"
        title="My Support Requests"
        description="Track active investigations, review proposals, and respond when additional information is needed."
        actions={
          <Link
            to="/customer/requests/new"
            className={buttonClassName("primary", "sm")}
          >
            <PlusCircle size={15} aria-hidden="true" />
            <span>New Request</span>
          </Link>
        }
      />

      <Card>
        {workflowsQuery.isLoading ? (
          <LoadingState label="Loading support requests..." />
        ) : error ? (
          <ErrorState
            title="Unable to load support requests"
            message={error.message}
            correlationId={error.correlationId}
            onRetry={() => void workflowsQuery.refetch()}
          />
        ) : items.length === 0 && page > 0 ? (
          <>
            <EmptyState
              title={`No support requests on page ${page + 1}.`}
              description="You have reached the end of your request history. Return to the previous page to view your requests."
            />
            <div className={styles.pagination}>
              <span>Page {page + 1}</span>
              <div className={styles.paginationButtons}>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                >
                  Previous
                </Button>
                <Button variant="secondary" size="sm" disabled>
                  Next
                </Button>
              </div>
            </div>
          </>
        ) : items.length === 0 ? (
          <EmptyState
            title="You have no support requests yet."
            description="Submit a support request to get help with an order, refund, or policy question."
            action={
              <Link
                to="/customer/requests/new"
                className={buttonClassName("primary", "sm")}
              >
                Submit First Request
              </Link>
            }
          />
        ) : (
          <>
            <div className={styles.toolbar}>
              <div className={styles.toolbarControls}>
                <div className={styles.searchField}>
                  <Input
                    label="Search loaded requests"
                    type="search"
                    placeholder="Search by request, stage, or status..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                  />
                </div>
                <div className={styles.filterGroup}>
                  <label htmlFor={statusSelectId} className={styles.filterLabel}>
                    Status (loaded page)
                  </label>
                  <select
                    id={statusSelectId}
                    className={styles.select}
                    value={statusFilter}
                    onChange={(e) =>
                      setStatusFilter(e.target.value as WorkflowStatus | "")
                    }
                  >
                    <option value="">All statuses</option>
                    <option value="needs_information">Awaiting Your Response</option>
                    <option value="awaiting_approval">Under Review</option>
                    <option value="running">In Progress</option>
                    <option value="pending_verification">Pending Verification</option>
                    <option value="completed">Resolved</option>
                    <option value="escalated">Escalated</option>
                    <option value="rejected">Rejected</option>
                    <option value="failed">Failed</option>
                  </select>
                </div>
              </div>
              {hasActiveLocalFilter ? (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    setSearchQuery("");
                    setStatusFilter("");
                  }}
                >
                  Clear filters
                </Button>
              ) : null}
            </div>

            <p className={styles.scopeNote}>
              Search and status filters apply to the {items.length} request
              {items.length === 1 ? "" : "s"} loaded on page {page + 1}.
            </p>

            <DataTable
              columns={columns}
              rows={filteredItems}
              getRowKey={(wf) => wf.thread_id}
              ariaLabel="Customer support requests"
              emptyState={
                <EmptyState
                  title="No requests on this page match your filter."
                  description="Clear the search or status filter, or check another page."
                  action={
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => {
                        setSearchQuery("");
                        setStatusFilter("");
                      }}
                    >
                      Clear filters
                    </Button>
                  }
                />
              }
              rowActions={(wf) => (
                <Link
                  to={`/customer/requests/${wf.thread_id}`}
                  className={buttonClassName("secondary", "sm")}
                >
                  View Details
                </Link>
              )}
            />

            <div className={styles.pagination}>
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
    </div>
  );
}
