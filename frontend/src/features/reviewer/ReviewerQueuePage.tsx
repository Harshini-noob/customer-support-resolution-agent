import { ShieldAlert } from "lucide-react";
import { useId, useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Button, Card, ErrorState, LoadingState } from "@/components";
import {
  formatIsoDate,
  formatMinorCurrency,
} from "@/features/customer/customerFormatters";
import {
  getApprovalStatusVariant,
  getRiskLevelVariant,
} from "@/features/reviewer/reviewerFormatters";
import { useReviewerWorkflows } from "@/features/reviewer/useReviewerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type { ApprovalStatus } from "@/types/api";
import styles from "./ReviewerPages.module.css";

const PAGE_SIZE = 10;

export function ReviewerQueuePage() {
  const statusFilterId = useId();
  const riskFilterId = useId();

  const [statusFilter, setStatusFilter] = useState<ApprovalStatus | "">("");
  const [riskFilter, setRiskFilter] = useState<string>("");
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

  return (
    <Card
      title="Approval Queue"
      subtitle="Filter and inspect workflows requiring reviewer oversight."
    >
      <div className={styles.filterBar}>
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
        <p style={{ margin: 0, color: "var(--color-text-secondary)", fontSize: "var(--text-sm)" }}>
          No workflows match the selected filters.
        </p>
      ) : (
        <>
          <div className={styles.tableWrap}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th scope="col">Workflow</th>
                  <th scope="col">Customer</th>
                  <th scope="col">Resolution</th>
                  <th scope="col">Amount</th>
                  <th scope="col">Risk</th>
                  <th scope="col">Status</th>
                  <th scope="col">Created</th>
                  <th scope="col">Action</th>
                </tr>
              </thead>
              <tbody>
                {items.map((item) => {
                  const isHighRisk = item.risk_level.toLowerCase() === "high";
                  return (
                    <tr
                      key={item.approval_id}
                      className={isHighRisk ? styles.highRiskRow : undefined}
                    >
                      <td className={styles.mono}>
                        {isHighRisk ? (
                          <ShieldAlert
                            size={14}
                            aria-hidden="true"
                            style={{
                              marginRight: "0.25rem",
                              verticalAlign: "middle",
                              color: "var(--color-danger)",
                            }}
                          />
                        ) : null}
                        {item.thread_id}
                      </td>
                      <td>Customer #{item.customer_id}</td>
                      <td>{item.resolution_type}</td>
                      <td>
                        {item.amount_minor != null && item.currency
                          ? formatMinorCurrency(item.amount_minor, item.currency)
                          : "—"}
                      </td>
                      <td>
                        <Badge variant={getRiskLevelVariant(item.risk_level)}>
                          {item.risk_level}
                        </Badge>
                      </td>
                      <td>
                        <Badge variant={getApprovalStatusVariant(item.approval_status)}>
                          {item.approval_status}
                        </Badge>
                      </td>
                      <td>{formatIsoDate(item.created_at)}</td>
                      <td>
                        <Link to={`/reviewer/workflows/${item.thread_id}`}>
                          <Button variant="secondary" size="sm">
                            Inspect
                          </Button>
                        </Link>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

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
