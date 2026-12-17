import { History } from "lucide-react";
import { useId, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  Badge,
  buttonClassName,
  Card,
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  type BadgeVariant,
} from "@/components";
import { formatIsoDate } from "@/features/customer/customerFormatters";
import { formatEscalationCategory } from "@/features/reviewer/reviewerFormatters";
import { useReviewerWorkflowAudit } from "@/features/reviewer/useReviewerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type { ReviewerAuditEvent } from "@/types/api";
import styles from "./ReviewerPages.module.css";

const SENSITIVE_META_KEY_RE =
  /(token|secret|password|authorization|idempotency|fingerprint|traceback|stack)/i;

interface AuditClassification {
  stage: string;
  label: string;
  outcome: string;
  variant: BadgeVariant;
}

function classifyAuditEvent(event: ReviewerAuditEvent): AuditClassification {
  const meta = event.metadata ?? {};
  switch (event.event_type) {
    case "risk_assessed":
      return {
        stage: "Risk Assessment",
        label: "Risk Assessed",
        outcome: String(meta.risk_level ?? "assessed"),
        variant: meta.risk_level === "high" ? "danger" : "info",
      };
    case "approval_requested":
      return {
        stage: "Approval or Rejection",
        label: "Approval Requested (Proposed)",
        outcome: "pending",
        variant: "warning",
      };
    case "approval_granted":
      return {
        stage: "Approval or Rejection",
        label: "Approval Granted",
        outcome: "approved",
        variant: "info",
      };
    case "approval_rejected":
      return {
        stage: "Approval or Rejection",
        label: "Approval Rejected",
        outcome: "rejected",
        variant: "danger",
      };
    case "approval_cancelled":
      return {
        stage: "Approval or Rejection",
        label: "Approval Cancelled",
        outcome: "cancelled",
        variant: "neutral",
      };
    case "execution_authorization_issued":
      return {
        stage: "Authorization",
        label: "Execution Authorization Issued",
        outcome: "authorized",
        variant: "info",
      };
    case "execution_attempted":
      return {
        stage: "Execution",
        label: "Execution Attempted",
        outcome: "attempted",
        variant: "neutral",
      };
    case "execution_outcome": {
      const verStatus = String(meta.verification_status ?? "").toLowerCase();
      if (verStatus === "succeeded") {
        return {
          stage: "Execution",
          label: "Execution Succeeded",
          outcome: "succeeded",
          variant: "success",
        };
      }
      if (verStatus === "pending" || verStatus === "unknown") {
        return {
          stage: "Execution",
          label: "Execution Pending / Unknown",
          outcome: verStatus,
          variant: "warning",
        };
      }
      if (verStatus === "failed" || verStatus === "rejected") {
        return {
          stage: "Execution",
          label: "Execution Failed",
          outcome: verStatus,
          variant: "danger",
        };
      }
      return {
        stage: "Execution",
        label: "Execution Recorded",
        outcome: verStatus || "recorded",
        variant: "info",
      };
    }
    case "execution_uncertain":
      return {
        stage: "Execution",
        label: "Execution Pending / Unknown",
        outcome: "uncertain",
        variant: "warning",
      };
    case "execution_conflict":
      return {
        stage: "Execution",
        label: "Execution Conflict",
        outcome: "conflict",
        variant: "danger",
      };
    case "outcome_verified": {
      const status = String(meta.status ?? "verified").toLowerCase();
      return {
        stage: "Verification",
        label: "Verification Completed",
        outcome: status,
        variant: status === "succeeded" ? "success" : "info",
      };
    }
    case "refund_reconciled":
    case "refund_reconciliation_succeeded":
      return {
        stage: "Refund Reconciliation",
        label: "Refund Reconciled",
        outcome: String(meta.status ?? "reconciled"),
        variant: "success",
      };
    case "refund_reconciliation_failed":
      return {
        stage: "Refund Reconciliation",
        label: "Refund Reconciliation Failed",
        outcome: String(meta.status ?? "failed"),
        variant: "danger",
      };
    default:
      return {
        stage: "Workflow Lifecycle",
        label: event.event_type,
        outcome: "recorded",
        variant: "neutral",
      };
  }
}

function getSafeMetadataEntries(
  metadata: Record<string, unknown>,
): Array<[string, string]> {
  const entries: Array<[string, string]> = [];
  for (const [key, value] of Object.entries(metadata)) {
    if (SENSITIVE_META_KEY_RE.test(key)) continue;
    if (value === null || value === undefined) continue;
    if (typeof value === "string" && value === "[REDACTED]") continue;
    const formatted =
      typeof value === "object" ? JSON.stringify(value) : String(value);
    entries.push([key, formatted]);
  }
  return entries;
}

export function ReviewerAuditPage() {
  const { threadId } = useParams<{ threadId: string }>();
  const eventTypeSelectId = useId();
  const sortOrderSelectId = useId();

  const auditQuery = useReviewerWorkflowAudit(threadId);
  const [eventTypeFilter, setEventTypeFilter] = useState<string>("");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("asc");

  const events = auditQuery.data?.events ?? [];
  const availableTypes = useMemo(
    () => Array.from(new Set(events.map((e) => e.event_type))),
    [events],
  );

  const visibleEvents = useMemo(() => {
    const filtered = eventTypeFilter
      ? events.filter((e) => e.event_type === eventTypeFilter)
      : [...events];
    return sortOrder === "desc" ? [...filtered].reverse() : filtered;
  }, [events, eventTypeFilter, sortOrder]);

  if (auditQuery.isLoading) {
    return <LoadingState label="Loading workflow audit trail..." />;
  }

  if (auditQuery.error) {
    const apiErr =
      auditQuery.error instanceof ApiClientError ? auditQuery.error : null;
    const title =
      apiErr?.status === 403
        ? "Access denied"
        : apiErr?.status === 404
          ? "Workflow not found"
          : "Unable to load audit trail";

    return (
      <Card
        title="Workflow Audit Trail"
        actions={
          <Link
            to={`/reviewer/workflows/${threadId ?? ""}`}
            className={buttonClassName("secondary", "sm")}
          >
            Back to Workflow
          </Link>
        }
      >
        <ErrorState
          title={title}
          message={apiErr?.message ?? "An unexpected error occurred."}
          correlationId={apiErr?.correlationId}
          onRetry={
            apiErr && (apiErr.status === 403 || apiErr.status === 404)
              ? undefined
              : () => void auditQuery.refetch()
          }
        />
      </Card>
    );
  }

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Audit Trail"
        title="Workflow Audit Trail"
        description={
          auditQuery.data?.workflow_reference
            ? `Workflow Reference: ${auditQuery.data.workflow_reference}`
            : `Thread ID: ${auditQuery.data?.thread_id ?? threadId ?? "unknown"}`
        }
        actions={
          <Link
            to={`/reviewer/workflows/${threadId ?? ""}`}
            className={buttonClassName("secondary", "sm")}
          >
            Back to Workflow
          </Link>
        }
      />

      <div className={styles.infoBanner} role="note">
        Approval granted does not mean execution succeeded. Execution succeeded
        does not mean outcome verification succeeded. Verification succeeded does
        not mean refund reconciliation succeeded.
      </div>

      <Card>
        <div className={styles.filterBar}>
          <div className={styles.filterGroup}>
            <label htmlFor={eventTypeSelectId} className={styles.filterLabel}>
              Event Type
            </label>
            <select
              id={eventTypeSelectId}
              className={styles.select}
              value={eventTypeFilter}
              onChange={(e) => setEventTypeFilter(e.target.value)}
            >
              <option value="">All event types</option>
              {availableTypes.map((type) => (
                <option key={type} value={type}>
                  {formatEscalationCategory(type)}
                </option>
              ))}
            </select>
          </div>

          <div className={styles.filterGroup}>
            <label htmlFor={sortOrderSelectId} className={styles.filterLabel}>
              Chronological Order
            </label>
            <select
              id={sortOrderSelectId}
              className={styles.select}
              value={sortOrder}
              onChange={(e) => setSortOrder(e.target.value as "asc" | "desc")}
            >
              <option value="asc">Oldest first</option>
              <option value="desc">Newest first</option>
            </select>
          </div>
        </div>

        {visibleEvents.length === 0 ? (
          <EmptyState
            icon={<History size={18} />}
            title="No audit events recorded for this workflow."
            description="Persisted lifecycle events will appear here in chronological order."
          />
        ) : (
          <ol className={styles.list} aria-label="Audit history timeline">
            {visibleEvents.map((event) => {
              const info = classifyAuditEvent(event);
              const safeMeta = getSafeMetadataEntries(event.metadata);
              return (
                <li key={event.event_id} className={styles.listItem}>
                  <div className={styles.itemPrimary}>
                    <span className={styles.mono}>
                      <History
                        size={14}
                        aria-hidden="true"
                        className={styles.inlineIcon}
                      />
                      [{info.stage}] {info.label}
                    </span>
                    <span className={styles.itemMeta}>
                      {formatIsoDate(event.created_at)} · Actor: {event.actor_type}
                      {event.actor_id ? ` (${event.actor_id})` : ""} · Event ID:{" "}
                      {event.event_id}
                    </span>
                    {safeMeta.length > 0 ? (
                      <div className={styles.metaChipList}>
                        {safeMeta.map(([k, v]) => (
                          <span key={k} className={styles.metaChip}>
                            {k}: {v}
                          </span>
                        ))}
                      </div>
                    ) : null}
                  </div>
                  <div className={styles.itemActions}>
                    <Badge variant={info.variant}>{info.outcome}</Badge>
                  </div>
                </li>
              );
            })}
          </ol>
        )}
      </Card>
    </div>
  );
}
