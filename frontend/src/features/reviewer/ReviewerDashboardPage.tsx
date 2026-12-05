import { ArrowRight, ShieldAlert } from "lucide-react";
import { Link } from "react-router-dom";
import { Badge, Button, Card, ErrorState, LoadingState } from "@/components";
import {
  formatIsoDate,
  formatMinorCurrency,
} from "@/features/customer/customerFormatters";
import {
  computeSampleMetrics,
  getApprovalStatusVariant,
  getRiskLevelVariant,
} from "@/features/reviewer/reviewerFormatters";
import { useReviewerWorkflows } from "@/features/reviewer/useReviewerQueries";
import { ApiClientError } from "@/lib/apiClient";
import styles from "./ReviewerPages.module.css";

export function ReviewerDashboardPage() {
  const sampleQuery = useReviewerWorkflows({ limit: 50, offset: 0 });
  const pendingQuery = useReviewerWorkflows({
    status: "pending",
    limit: 5,
    offset: 0,
  });

  const sampleItems = sampleQuery.data?.workflows ?? [];
  const metrics = computeSampleMetrics(sampleItems);
  const pendingItems = pendingQuery.data?.workflows ?? [];

  const sampleError =
    sampleQuery.error instanceof ApiClientError ? sampleQuery.error : null;
  const pendingError =
    pendingQuery.error instanceof ApiClientError ? pendingQuery.error : null;

  return (
    <div className={styles.stack}>
      <Card>
        <div className={styles.headerRow}>
          <div>
            <h1 className={styles.pageTitle}>Reviewer Operations</h1>
            <p className={styles.pageSubtitle}>
              Loaded queue sample (up to 50 most recent approval records; not
              account-wide totals).
            </p>
          </div>
          <Link to="/reviewer/queue">
            <Button variant="primary">
              <span>Open Approval Queue</span>
              <ArrowRight size={16} aria-hidden="true" />
            </Button>
          </Link>
        </div>
      </Card>

      {sampleError ? (
        <ErrorState
          title="Unable to load queue metrics"
          message={sampleError.message}
          correlationId={sampleError.correlationId}
          onRetry={() => void sampleQuery.refetch()}
        />
      ) : (
        <section aria-label="Loaded queue sample metrics" className={styles.summaryGrid}>
          <div className={styles.statCard}>
            <p className={styles.statLabel}>Pending (in sample)</p>
            <p className={styles.statValue} data-testid="rev-stat-pending">
              {sampleQuery.isLoading ? "—" : metrics.pendingCount}
            </p>
          </div>
          <div className={styles.statCard}>
            <p className={styles.statLabel}>High Risk (in sample)</p>
            <p className={styles.statValue} data-testid="rev-stat-high">
              {sampleQuery.isLoading ? "—" : metrics.highRiskCount}
            </p>
          </div>
          <div className={styles.statCard}>
            <p className={styles.statLabel}>Medium Risk (in sample)</p>
            <p className={styles.statValue} data-testid="rev-stat-medium">
              {sampleQuery.isLoading ? "—" : metrics.mediumRiskCount}
            </p>
          </div>
          <div className={styles.statCard}>
            <p className={styles.statLabel}>Other Statuses (in sample)</p>
            <p className={styles.statValue} data-testid="rev-stat-other">
              {sampleQuery.isLoading ? "—" : metrics.otherStatusCount}
            </p>
          </div>
        </section>
      )}

      <Card
        title="Recent Pending Approvals"
        subtitle="Workflows currently awaiting human authorization."
        actions={
          <Link to="/reviewer/queue">
            <Button variant="ghost" size="sm">
              <span>View full queue</span>
              <ArrowRight size={14} aria-hidden="true" />
            </Button>
          </Link>
        }
      >
        {pendingQuery.isLoading ? (
          <LoadingState label="Loading pending approvals..." />
        ) : pendingError ? (
          <ErrorState
            title="Unable to load pending approvals"
            message={pendingError.message}
            correlationId={pendingError.correlationId}
            onRetry={() => void pendingQuery.refetch()}
          />
        ) : pendingItems.length === 0 ? (
          <p style={{ margin: 0, color: "var(--color-text-secondary)", fontSize: "var(--text-sm)" }}>
            No pending approvals in the queue.
          </p>
        ) : (
          <ul className={styles.list}>
            {pendingItems.map((item) => {
              const isHighRisk = item.risk_level.toLowerCase() === "high";
              return (
                <li
                  key={item.approval_id}
                  className={[
                    styles.listItem,
                    isHighRisk ? styles.highRiskItem : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                >
                  <div className={styles.itemPrimary}>
                    <span className={styles.mono}>
                      {isHighRisk ? (
                        <ShieldAlert
                          size={14}
                          aria-hidden="true"
                          style={{
                            marginRight: "0.3rem",
                            verticalAlign: "middle",
                            color: "var(--color-danger)",
                          }}
                        />
                      ) : null}
                      Workflow #{item.thread_id} · Customer #{item.customer_id}
                    </span>
                    <span className={styles.itemMeta}>
                      {item.resolution_type}
                      {item.amount_minor != null && item.currency
                        ? ` · ${formatMinorCurrency(item.amount_minor, item.currency)}`
                        : ""}
                      {` · Created ${formatIsoDate(item.created_at)}`}
                    </span>
                  </div>
                  <div className={styles.itemActions}>
                    <Badge variant={getRiskLevelVariant(item.risk_level)}>
                      {item.risk_level} risk
                    </Badge>
                    <Badge variant={getApprovalStatusVariant(item.approval_status)}>
                      {item.approval_status}
                    </Badge>
                    <Link to={`/reviewer/workflows/${item.thread_id}`}>
                      <Button variant="secondary" size="sm">
                        Review
                      </Button>
                    </Link>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </Card>
    </div>
  );
}
