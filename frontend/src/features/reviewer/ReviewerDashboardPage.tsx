import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  ShieldAlert,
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
  formatIsoDate,
  formatMinorCurrency,
  formatWorkflowReference,
} from "@/features/customer/customerFormatters";
import {
  computeSampleMetrics,
  formatCompactId,
  formatEscalationCategory,
  getApprovalStatusVariant,
  getEscalationStatusVariant,
  getReviewerWorkflowIdentifier,
  getRiskLevelVariant,
  getWorkflowRouteId,
  formatStatusLabel,
} from "@/features/reviewer/reviewerFormatters";
import {
  useReviewerEscalations,
  useReviewerWorkflows,
} from "@/features/reviewer/useReviewerQueries";
import { ApiClientError } from "@/lib/apiClient";
import styles from "./ReviewerPages.module.css";

export function ReviewerDashboardPage() {
  const sampleQuery = useReviewerWorkflows({ limit: 50, offset: 0 });
  const pendingQuery = useReviewerWorkflows({
    status: "pending",
    limit: 5,
    offset: 0,
  });
  const openEscalationsQuery = useReviewerEscalations({
    status: "open",
    limit: 5,
    offset: 0,
  });

  const sampleItems = sampleQuery.data?.workflows ?? [];
  const metrics = computeSampleMetrics(sampleItems);
  const pendingItems = pendingQuery.data?.workflows ?? [];
  const openEscalations = openEscalationsQuery.data?.escalations ?? [];
  const completedDecisions = sampleItems
    .filter((item) => item.approval_status !== "pending")
    .slice(0, 5);

  const sampleError =
    sampleQuery.error instanceof ApiClientError ? sampleQuery.error : null;
  const pendingError =
    pendingQuery.error instanceof ApiClientError ? pendingQuery.error : null;
  const escalationError =
    openEscalationsQuery.error instanceof ApiClientError
      ? openEscalationsQuery.error
      : null;

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Reviewer Operations"
        title="Reviewer Operations"
        description="Loaded queue sample (up to 50 most recent approval records; not account-wide totals)."
        actions={
          <Link to="/reviewer/queue" className={buttonClassName("primary")}>
            <span>Open Approval Queue</span>
            <ArrowRight size={16} aria-hidden="true" />
          </Link>
        }
      />

      {sampleError ? (
        <ErrorState
          title="Unable to load queue metrics"
          message={sampleError.message}
          correlationId={sampleError.correlationId}
          onRetry={() => void sampleQuery.refetch()}
        />
      ) : (
        <section
          aria-label="Loaded queue sample metrics"
          className={styles.summaryGrid}
        >
          <StatCard
            label="Pending (in sample)"
            value={metrics.pendingCount}
            hint="Awaiting human decision"
            icon={<Clock size={16} />}
            tone="warning"
            loading={sampleQuery.isLoading}
            valueTestId="rev-stat-pending"
          />
          <StatCard
            label="High Risk (in sample)"
            value={metrics.highRiskCount}
            hint="Elevated evidence review"
            icon={<ShieldAlert size={16} />}
            tone="danger"
            loading={sampleQuery.isLoading}
            valueTestId="rev-stat-high"
          />
          <StatCard
            label="Medium Risk (in sample)"
            value={metrics.mediumRiskCount}
            hint="Standard oversight"
            icon={<AlertTriangle size={16} />}
            tone="accent"
            loading={sampleQuery.isLoading}
            valueTestId="rev-stat-medium"
          />
          <StatCard
            label="Other Statuses (in sample)"
            value={metrics.otherStatusCount}
            hint="Approved, rejected, expired, or cancelled"
            icon={<CheckCircle2 size={16} />}
            loading={sampleQuery.isLoading}
            valueTestId="rev-stat-other"
          />
        </section>
      )}

      <div className={styles.twoCol}>
        <Card
          title="Recent Pending Approvals"
          subtitle="Workflows currently awaiting human authorization."
          actions={
            <Link
              to="/reviewer/queue"
              className={buttonClassName("ghost", "sm")}
            >
              <span>View full queue</span>
              <ArrowRight size={14} aria-hidden="true" />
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
            <EmptyState
              title="No pending approvals in the queue."
              description="New workflows requiring human oversight will appear here."
            />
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
                            className={`${styles.inlineIcon} ${styles.dangerIcon}`}
                          />
                        ) : null}
                        {formatWorkflowReference(
                          item.workflow_reference,
                          item.thread_id,
                          "Workflow #",
                        )}{" "}
                        · Customer #{item.customer_id}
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
                        {formatStatusLabel(item.approval_status)}
                      </Badge>
                      <Link
                        to={`/reviewer/workflows/${getWorkflowRouteId(
                          item.workflow_reference,
                          item.thread_id,
                        )}`}
                        className={buttonClassName("secondary", "sm")}
                      >
                        Review
                      </Link>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </Card>

        <Card
          title="Recent Completed Decisions"
          subtitle="Approved, rejected, expired, or cancelled records from the loaded sample."
        >
          {sampleQuery.isLoading ? (
            <LoadingState label="Loading recent decisions..." />
          ) : sampleError ? (
            <ErrorState
              title="Unable to load recent decisions"
              message={sampleError.message}
              correlationId={sampleError.correlationId}
              onRetry={() => void sampleQuery.refetch()}
            />
          ) : completedDecisions.length === 0 ? (
            <EmptyState
              title="No completed decisions in the loaded sample."
              description="Completed approval decisions will appear here once processed."
            />
          ) : (
            <ul className={styles.list}>
              {completedDecisions.map((item) => (
                <li key={item.approval_id} className={styles.listItem}>
                  <div className={styles.itemPrimary}>
                    <span className={styles.mono}>
                      {formatWorkflowReference(
                        item.workflow_reference,
                        item.thread_id,
                        "Workflow #",
                      )}{" "}
                      · Customer #{item.customer_id}
                    </span>
                    <span className={styles.itemMeta}>
                      {item.resolution_type}
                      {item.amount_minor != null && item.currency
                        ? ` · ${formatMinorCurrency(item.amount_minor, item.currency)}`
                        : ""}
                      {` · Updated ${formatIsoDate(item.updated_at)}`}
                    </span>
                  </div>
                  <div className={styles.itemActions}>
                    <Badge variant={getApprovalStatusVariant(item.approval_status)}>
                      {formatStatusLabel(item.approval_status)}
                    </Badge>
                    <Link
                      to={`/reviewer/workflows/${getWorkflowRouteId(
                        item.workflow_reference,
                        item.thread_id,
                      )}`}
                      className={buttonClassName("ghost", "sm")}
                    >
                      Inspect
                    </Link>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <Card
        title="Open Escalations"
        subtitle="Escalated workflows requiring manual triage (separate from the approval queue)."
        actions={
          <Link
            to="/reviewer/escalations"
            className={buttonClassName("ghost", "sm")}
          >
            <span>Open Escalation Inbox</span>
            <ArrowRight size={14} aria-hidden="true" />
          </Link>
        }
      >
        {openEscalationsQuery.isLoading ? (
          <LoadingState label="Loading open escalations..." />
        ) : escalationError ? (
          <ErrorState
            title="Unable to load open escalations"
            message={escalationError.message}
            correlationId={escalationError.correlationId}
            onRetry={() => void openEscalationsQuery.refetch()}
          />
        ) : openEscalations.length === 0 ? (
          <EmptyState
            title="No open escalations."
            description="Escalated workflows awaiting reviewer triage will appear here."
          />
        ) : (
          <ul className={styles.list}>
            {openEscalations.map((esc) => {
              const idInfo = getReviewerWorkflowIdentifier(
                esc.workflow_reference,
                esc.thread_id,
              );
              return (
                <li key={esc.escalation_id} className={styles.listItem}>
                  <div className={styles.itemPrimary}>
                    <span className={styles.mono} title={`${idInfo.internalId} / ${esc.escalation_id}`}>
                      {idInfo.primary} · {formatCompactId(esc.escalation_id, 14)}
                    </span>
                    <span className={styles.itemMeta}>
                      {formatEscalationCategory(esc.escalation_category)}
                      {` · Created ${formatIsoDate(esc.created_at)}`}
                    </span>
                  </div>
                  <div className={styles.itemActions}>
                    <Badge variant={getEscalationStatusVariant(esc.status)}>
                      {formatStatusLabel(esc.status)}
                    </Badge>
                    <Link
                      to={`/reviewer/escalations/${esc.escalation_id}`}
                      className={buttonClassName("secondary", "sm")}
                    >
                      Inspect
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
