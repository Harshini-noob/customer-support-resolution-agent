import { RefreshCw } from "lucide-react";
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
import { formatIsoDate } from "@/features/customer/customerFormatters";
import {
  formatCompactId,
  formatEscalationCategory,
  getEscalationStatusVariant,
  getReviewerWorkflowIdentifier,
  formatStatusLabel,
} from "@/features/reviewer/reviewerFormatters";
import { useReviewerEscalations } from "@/features/reviewer/useReviewerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type { EscalationStatus, ReviewerEscalationItem } from "@/types/api";
import styles from "./ReviewerPages.module.css";

const PAGE_SIZE = 10;

const ESCALATION_CATEGORIES = [
  "unsupported_execution_action",
  "conflicting_evidence",
  "undetermined_policy",
  "no_relevant_evidence",
  "policy_unavailable",
  "resolution_escalated",
  "undetermined_resolution",
  "resolution_failed",
  "investigation_incomplete",
  "special_circumstances",
  "general",
] as const;

function summarizeReason(reason: string, maxLen = 72): string {
  const cleaned = reason.trim();
  if (cleaned.length <= maxLen) return cleaned;
  return `${cleaned.slice(0, maxLen - 1).trimEnd()}…`;
}

export function ReviewerEscalationsPage() {
  const statusFilterId = useId();
  const categoryFilterId = useId();

  const [statusFilter, setStatusFilter] = useState<EscalationStatus | "">("");
  const [categoryFilter, setCategoryFilter] = useState<string>("");
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(0);

  const offset = page * PAGE_SIZE;
  const escalationsQuery = useReviewerEscalations({
    status: statusFilter,
    category: categoryFilter,
    limit: PAGE_SIZE,
    offset,
  });

  const items = escalationsQuery.data?.escalations ?? [];
  const hasPrevious = page > 0;
  const hasNext = items.length === PAGE_SIZE;
  const error =
    escalationsQuery.error instanceof ApiClientError
      ? escalationsQuery.error
      : null;

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (item) =>
        item.escalation_id.toLowerCase().includes(q) ||
        (item.workflow_reference ?? "").toLowerCase().includes(q) ||
        item.thread_id.toLowerCase().includes(q) ||
        item.escalation_category.toLowerCase().includes(q) ||
        item.escalation_reason.toLowerCase().includes(q) ||
        (item.assigned_reviewer_id ?? "").toLowerCase().includes(q),
    );
  }, [items, searchQuery]);

  const columns: DataTableColumn<ReviewerEscalationItem>[] = [
    {
      key: "workflow",
      header: "Workflow",
      width: "10rem",
      render: (item) => {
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
      key: "escalation",
      header: "Escalation",
      mono: true,
      width: "9.5rem",
      render: (item) => (
        <span
          className={styles.compactIdCell}
          title={item.escalation_id}
          aria-label={item.escalation_id}
        >
          {formatCompactId(item.escalation_id, 14)}
        </span>
      ),
    },
    {
      key: "category",
      header: "Category",
      width: "10.5rem",
      render: (item) => formatEscalationCategory(item.escalation_category),
    },
    {
      key: "reason",
      header: "Reason",
      render: (item) => (
        <span className={styles.reasonCell} title={item.escalation_reason}>
          {summarizeReason(item.escalation_reason)}
        </span>
      ),
    },
    {
      key: "status",
      header: "Status",
      width: "8rem",
      render: (item) => (
        <Badge variant={getEscalationStatusVariant(item.status)}>
          {formatStatusLabel(item.status)}
        </Badge>
      ),
    },
    {
      key: "reviewer",
      header: "Assigned Reviewer",
      width: "9.5rem",
      render: (item) => (
        <span
          className={styles.compactIdCell}
          title={item.assigned_reviewer_id ?? undefined}
        >
          {item.assigned_reviewer_id ?? "Unassigned"}
        </span>
      ),
    },
    {
      key: "created",
      header: "Created",
      tabular: true,
      width: "10rem",
      render: (item) => formatIsoDate(item.created_at),
    },
  ];

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Reviewer Operations"
        title="Escalation Inbox"
        description="Inspect and triage escalated support workflows separately from financial approvals."
        actions={
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void escalationsQuery.refetch()}
            disabled={escalationsQuery.isFetching}
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>
              {escalationsQuery.isFetching ? "Refreshing..." : "Refresh"}
            </span>
          </Button>
        }
      />

      <Card>
        <div className={styles.filterBar}>
          <div className={styles.searchField}>
            <Input
              label="Search loaded page"
              type="search"
              placeholder="Filter by escalation ID, workflow ref, reason, or reviewer..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </div>

          <div className={styles.filterGroup}>
            <label htmlFor={statusFilterId} className={styles.filterLabel}>
              Escalation Status
            </label>
            <select
              id={statusFilterId}
              className={styles.select}
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value as EscalationStatus | "");
                setPage(0);
              }}
            >
              <option value="">All statuses</option>
              <option value="open">Open</option>
              <option value="acknowledged">Acknowledged</option>
              <option value="resolved">Resolved</option>
              <option value="dismissed">Dismissed</option>
            </select>
          </div>

          <div className={styles.filterGroup}>
            <label htmlFor={categoryFilterId} className={styles.filterLabel}>
              Category
            </label>
            <select
              id={categoryFilterId}
              className={styles.select}
              value={categoryFilter}
              onChange={(e) => {
                setCategoryFilter(e.target.value);
                setPage(0);
              }}
            >
              <option value="">All categories</option>
              {ESCALATION_CATEGORIES.map((cat) => (
                <option key={cat} value={cat}>
                  {formatEscalationCategory(cat)}
                </option>
              ))}
            </select>
          </div>
        </div>

        <p className={styles.scopeNote}>
          Status and category filters query the server; text search filters only
          the {items.length} record{items.length === 1 ? "" : "s"} on page{" "}
          {page + 1}.
        </p>

        {escalationsQuery.isLoading ? (
          <LoadingState label="Loading escalations..." />
        ) : error ? (
          <ErrorState
            title="Unable to load escalation inbox"
            message={error.message}
            correlationId={error.correlationId}
            onRetry={() => void escalationsQuery.refetch()}
          />
        ) : items.length === 0 ? (
          <>
            <EmptyState
              title={
                page > 0
                  ? `No escalations on page ${page + 1}.`
                  : "No escalations match the selected filters."
              }
              description={
                page > 0
                  ? "Return to the previous page to view loaded escalations."
                  : "Adjust status or category filters, or refresh to check for new escalations."
              }
            />
            {page > 0 ? (
              <div className={styles.paginationRow}>
                <span className={styles.paginationInfo}>Page {page + 1}</span>
                <div className={styles.paginationButtons}>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => setPage((prev) => Math.max(0, prev - 1))}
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
              getRowKey={(item) => item.escalation_id}
              ariaLabel="Escalation inbox"
              emptyState={
                <EmptyState
                  title="No escalations on this page match your search."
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
                  to={`/reviewer/escalations/${item.escalation_id}`}
                  className={buttonClassName("secondary", "sm")}
                >
                  Inspect
                </Link>
              )}
            />

            <div className={styles.paginationRow}>
              <span className={styles.paginationInfo}>
                Page {page + 1} · Showing {filteredItems.length} of{" "}
                {items.length} loaded
              </span>
              <div className={styles.paginationButtons}>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={!hasPrevious}
                  onClick={() => setPage((prev) => Math.max(0, prev - 1))}
                >
                  Previous
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={!hasNext}
                  onClick={() => setPage((prev) => prev + 1)}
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
