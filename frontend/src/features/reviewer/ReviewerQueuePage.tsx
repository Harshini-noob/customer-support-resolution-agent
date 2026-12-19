import { ShieldAlert } from "lucide-react";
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
  formatMinorCurrency,
} from "@/features/customer/customerFormatters";
import {
  getApprovalStatusVariant,
  getReviewerWorkflowIdentifier,
  getRiskLevelVariant,
  getWorkflowRouteId,
  formatStatusLabel,
} from "@/features/reviewer/reviewerFormatters";
import { useReviewerWorkflows } from "@/features/reviewer/useReviewerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type { ApprovalStatus, ReviewerWorkflowQueueItem } from "@/types/api";
import styles from "./ReviewerPages.module.css";

const PAGE_SIZE = 10;

export function ReviewerQueuePage() {
  const statusFilterId = useId();
  const riskFilterId = useId();

  const [statusFilter, setStatusFilter] = useState<ApprovalStatus | "">("");
  const [riskFilter, setRiskFilter] = useState<string>("");
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(0);

  const offset = page * PAGE_SIZE;
  const queueQuery = useReviewerWorkflows({
    status: statusFilter,
    risk_level: riskFilter,
    limit: PAGE_SIZE,
    offset,
  });

  const items = queueQuery.data?.workflows ?? [];
  const hasPrevious = page > 0;
  const hasNext = items.length === PAGE_SIZE;
  const error =
    queueQuery.error instanceof ApiClientError ? queueQuery.error : null;

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (item) =>
        (item.workflow_reference ?? "").toLowerCase().includes(q) ||
        item.thread_id.toLowerCase().includes(q) ||
        `customer #${item.customer_id}`.toLowerCase().includes(q) ||
        item.resolution_type.toLowerCase().includes(q),
    );
  }, [items, searchQuery]);

  const columns: DataTableColumn<ReviewerWorkflowQueueItem>[] = [
    {
      key: "workflow",
      header: "Workflow",
      width: "10.5rem",
      render: (item) => {
        const isHighRisk = item.risk_level.toLowerCase() === "high";
        const idInfo = getReviewerWorkflowIdentifier(
          item.workflow_reference,
          item.thread_id,
        );
        return (
          <div className={styles.idStack} title={idInfo.internalId}>
            <span
              className={[
                styles.idPrimary,
                !idInfo.isFriendly ? styles.idPending : "",
              ]
                .filter(Boolean)
                .join(" ")}
            >
              {isHighRisk ? (
                <ShieldAlert
                  size={14}
                  aria-hidden="true"
                  className={`${styles.inlineIcon} ${styles.dangerIcon}`}
                />
              ) : null}
              {idInfo.primary}
            </span>
            {idInfo.secondary ? (
              <span className={styles.idSecondary} aria-label={`Internal workflow ID ${idInfo.internalId}`}>
                {idInfo.secondary}
              </span>
            ) : null}
          </div>
        );
      },
    },
    {
      key: "customer",
      header: "Customer",
      render: (item) => `Customer #${item.customer_id}`,
    },
    {
      key: "resolution",
      header: "Resolution",
      render: (item) => item.resolution_type,
    },
    {
      key: "amount",
      header: "Amount",
      align: "right",
      tabular: true,
      render: (item) =>
        item.amount_minor != null && item.currency
          ? formatMinorCurrency(item.amount_minor, item.currency)
          : "—",
    },
    {
      key: "risk",
      header: "Risk",
      render: (item) => (
        <Badge variant={getRiskLevelVariant(item.risk_level)}>
          {item.risk_level}
        </Badge>
      ),
    },
    {
      key: "status",
      header: "Status",
      render: (item) => (
        <Badge variant={getApprovalStatusVariant(item.approval_status)}>
          {formatStatusLabel(item.approval_status)}
        </Badge>
      ),
    },
    {
      key: "created",
      header: "Created",
      tabular: true,
      render: (item) => formatIsoDate(item.created_at),
    },
  ];

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Reviewer Operations"
        title="Approval Queue"
        description="Filter and inspect workflows requiring human authorization."
      />

      <Card>
        <div className={styles.filterBar}>
          <div className={styles.searchField}>
            <Input
              label="Search loaded page"
              type="search"
              placeholder="Filter by workflow ID, customer, or resolution..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </div>

          <div className={styles.filterGroup}>
            <label htmlFor={statusFilterId} className={styles.filterLabel}>
              Approval Status
            </label>
            <select
              id={statusFilterId}
              className={styles.select}
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value as ApprovalStatus | "");
                setPage(0);
              }}
            >
              <option value="">All statuses</option>
              <option value="pending">Pending</option>
              <option value="approved">Approved</option>
              <option value="rejected">Rejected</option>
              <option value="expired">Expired</option>
              <option value="cancelled">Cancelled</option>
            </select>
          </div>

          <div className={styles.filterGroup}>
            <label htmlFor={riskFilterId} className={styles.filterLabel}>
              Risk Level
            </label>
            <select
              id={riskFilterId}
              className={styles.select}
              value={riskFilter}
              onChange={(e) => {
                setRiskFilter(e.target.value);
                setPage(0);
              }}
            >
              <option value="">All risk levels</option>
              <option value="high">High</option>
              <option value="medium">Medium</option>
              <option value="low">Low</option>
            </select>
          </div>
        </div>

        <p className={styles.scopeNote}>
          Approval status and risk filters query the server; text search filters
          only the {items.length} record{items.length === 1 ? "" : "s"} on page{" "}
          {page + 1}.
        </p>

        {queueQuery.isLoading ? (
          <LoadingState label="Loading approval queue..." />
        ) : error ? (
          <ErrorState
            title="Unable to load approval queue"
            message={error.message}
            correlationId={error.correlationId}
            onRetry={() => void queueQuery.refetch()}
          />
        ) : items.length === 0 ? (
          <>
            <EmptyState
              title={
                page > 0
                  ? `No approval records on page ${page + 1}.`
                  : "No workflows match the selected filters."
              }
              description={
                page > 0
                  ? "Return to the previous page to view loaded approval records."
                  : "Adjust status or risk level filters to inspect other approval records."
              }
            />
            {page > 0 ? (
              <div className={styles.paginationBar}>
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
            ) : null}
          </>
        ) : (
          <>
            <DataTable
              columns={columns}
              rows={filteredItems}
              getRowKey={(item) => item.approval_id}
              ariaLabel="Approval queue"
              getRowClassName={(item) =>
                item.risk_level.toLowerCase() === "high"
                  ? styles.highRiskRow
                  : undefined
              }
              emptyState={
                <EmptyState
                  title="No workflows on this page match your search."
                  description="Clear the text search or check another page."
                  action={
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => setSearchQuery("")}
                    >
                      Clear search
                    </Button>
                  }
                />
              }
              rowActions={(item) => (
                <Link
                  to={`/reviewer/workflows/${getWorkflowRouteId(
                    item.workflow_reference,
                    item.thread_id,
                  )}`}
                  className={buttonClassName("secondary", "sm")}
                >
                  Inspect
                </Link>
              )}
            />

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
    </div>
  );
}
