import { CheckCircle2, RefreshCw, ShieldAlert, XCircle } from "lucide-react";
import { useId, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import {
  Badge,
  Button,
  buttonClassName,
  Card,
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
} from "@/components";
import {
  formatIsoDate,
  getCustomerStageLabel,
} from "@/features/customer/customerFormatters";
import {
  formatCompactId,
  formatEscalationCategory,
  getEscalationStatusVariant,
  getReviewerWorkflowIdentifier,
  getWorkflowRouteId,
  formatStatusLabel,
} from "@/features/reviewer/reviewerFormatters";
import {
  useAcknowledgeEscalation,
  useDismissEscalation,
  useResolveEscalation,
  useReviewerEscalationDetail,
} from "@/features/reviewer/useReviewerQueries";
import { ApiClientError } from "@/lib/apiClient";
import styles from "./ReviewerPages.module.css";

const MAX_NOTE_LENGTH = 2000;

export function ReviewerEscalationDetailPage() {
  const { escalationId } = useParams<{ escalationId: string }>();
  const resolveNoteId = useId();
  const dismissReasonId = useId();

  const detailQuery = useReviewerEscalationDetail(escalationId);
  const acknowledgeMutation = useAcknowledgeEscalation(escalationId);
  const resolveMutation = useResolveEscalation(escalationId);
  const dismissMutation = useDismissEscalation(escalationId);

  const [activePanel, setActivePanel] = useState<"none" | "resolve" | "dismiss">(
    "none",
  );
  const [resolutionNotes, setResolutionNotes] = useState("");
  const [dismissReason, setDismissReason] = useState("");
  const [resolveConfirmPending, setResolveConfirmPending] = useState(false);
  const [dismissConfirmPending, setDismissConfirmPending] = useState(false);
  const [formValidationError, setFormValidationError] = useState<string | null>(
    null,
  );
  const [actionError, setActionError] = useState<{
    message: string;
    correlationId: string | null;
  } | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);

  const isMutating =
    acknowledgeMutation.isPending ||
    resolveMutation.isPending ||
    dismissMutation.isPending;

  if (detailQuery.isLoading) {
    return <LoadingState label="Loading escalation details..." />;
  }

  if (detailQuery.error) {
    const apiErr =
      detailQuery.error instanceof ApiClientError ? detailQuery.error : null;
    const title =
      apiErr?.status === 403
        ? "Access denied"
        : apiErr?.status === 404
          ? "Escalation not found"
          : "Unable to load escalation";
    return (
      <Card
        title="Escalation Detail"
        actions={
          <Link
            to="/reviewer/escalations"
            className={buttonClassName("secondary", "sm")}
          >
            Back to Escalations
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
              : () => void detailQuery.refetch()
          }
        />
      </Card>
    );
  }

  const escalation = detailQuery.data;
  if (!escalation) return null;

  const isOpen = escalation.status === "open";
  const isActive =
    escalation.status === "open" || escalation.status === "acknowledged";
  const workflowIdInfo = getReviewerWorkflowIdentifier(
    escalation.workflow_reference,
    escalation.thread_id,
  );
  const compactEscalationId = formatCompactId(escalation.escalation_id, 14);

  async function handleAcknowledge() {
    setActionError(null);
    setActionNotice(null);
    setFormValidationError(null);
    try {
      await acknowledgeMutation.mutateAsync();
      setActionNotice("Escalation acknowledged.");
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null;
      setActionError({
        message: apiErr?.message ?? "Unable to acknowledge escalation.",
        correlationId: apiErr?.correlationId ?? null,
      });
    }
  }

  function handleResolvePrepare(event: FormEvent) {
    event.preventDefault();
    setActionError(null);
    setActionNotice(null);
    if (!resolutionNotes.trim()) {
      setFormValidationError("A resolution note is required.");
      return;
    }
    setFormValidationError(null);
    setResolveConfirmPending(true);
  }

  async function handleResolveConfirm() {
    const cleaned = resolutionNotes.trim();
    if (!cleaned) {
      setFormValidationError("A resolution note is required.");
      setResolveConfirmPending(false);
      return;
    }
    setActionError(null);
    try {
      await resolveMutation.mutateAsync({ resolution_notes: cleaned });
      setActivePanel("none");
      setResolveConfirmPending(false);
      setResolutionNotes("");
      setActionNotice("Escalation marked as resolved.");
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null;
      setResolveConfirmPending(false);
      setActionError({
        message: apiErr?.message ?? "Unable to resolve escalation.",
        correlationId: apiErr?.correlationId ?? null,
      });
    }
  }

  function handleDismissPrepare(event: FormEvent) {
    event.preventDefault();
    setActionError(null);
    setActionNotice(null);
    if (!dismissReason.trim()) {
      setFormValidationError("A dismissal reason is required.");
      return;
    }
    setFormValidationError(null);
    setDismissConfirmPending(true);
  }

  async function handleDismissConfirm() {
    const cleaned = dismissReason.trim();
    if (!cleaned) {
      setFormValidationError("A dismissal reason is required.");
      setDismissConfirmPending(false);
      return;
    }
    setActionError(null);
    try {
      await dismissMutation.mutateAsync({ reason: cleaned });
      setActivePanel("none");
      setDismissConfirmPending(false);
      setDismissReason("");
      setActionNotice("Escalation dismissed.");
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null;
      setDismissConfirmPending(false);
      setActionError({
        message: apiErr?.message ?? "Unable to dismiss escalation.",
        correlationId: apiErr?.correlationId ?? null,
      });
    }
  }

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Escalation Review"
        title={`Escalation for ${workflowIdInfo.primary}`}
        description={`Case ${compactEscalationId} · Source stage: ${getCustomerStageLabel(escalation.source_stage)}`}
        actions={
          <div className={styles.decisionActions}>
            <Link
              to="/reviewer/escalations"
              className={buttonClassName("secondary", "sm")}
            >
              Back to Escalations
            </Link>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => void detailQuery.refetch()}
              disabled={detailQuery.isFetching}
            >
              <RefreshCw size={14} aria-hidden="true" />
              <span>{detailQuery.isFetching ? "Refreshing..." : "Refresh"}</span>
            </Button>
          </div>
        }
      />

      {actionNotice ? (
        <div role="status" className={styles.noticeBanner}>
          {actionNotice}
        </div>
      ) : null}

      {actionError ? (
        <ErrorState
          title="Escalation action failed"
          message={actionError.message}
          correlationId={actionError.correlationId}
        />
      ) : null}

      <div className={styles.splitLayout}>
        <div className={styles.stack}>
          <Card
            title="Escalation Summary"
            subtitle="Persisted escalation context from the support workflow."
            actions={
              <Badge variant={getEscalationStatusVariant(escalation.status)}>
                {formatStatusLabel(escalation.status)}
              </Badge>
            }
          >
            <div className={styles.kvGrid}>
              <div>
                <p className={styles.kvLabel}>Escalation Reference</p>
                <p
                  className={`${styles.kvValue} ${styles.mono}`}
                  title={escalation.escalation_id}
                >
                  {compactEscalationId}
                </p>
                {compactEscalationId !== escalation.escalation_id ? (
                  <p className={styles.idSecondary} title={escalation.escalation_id}>
                    {escalation.escalation_id}
                  </p>
                ) : null}
              </div>
              <div>
                <p className={styles.kvLabel}>Workflow Reference</p>
                <p
                  className={`${styles.kvValue} ${styles.mono} ${
                    !workflowIdInfo.isFriendly ? styles.idPending : ""
                  }`}
                  title={workflowIdInfo.internalId}
                >
                  {workflowIdInfo.primary}
                </p>
                {workflowIdInfo.secondary ? (
                  <p
                    className={styles.idSecondary}
                    title={workflowIdInfo.internalId}
                    aria-label={`Internal workflow ID ${workflowIdInfo.internalId}`}
                  >
                    {workflowIdInfo.secondary}
                  </p>
                ) : null}
              </div>
              <div>
                <p className={styles.kvLabel}>Category</p>
                <p className={styles.kvValue}>
                  {formatEscalationCategory(escalation.escalation_category)}
                </p>
              </div>
              <div>
                <p className={styles.kvLabel}>Source Stage</p>
                <p className={styles.kvValue}>{getCustomerStageLabel(escalation.source_stage)}</p>
              </div>
              <div>
                <p className={styles.kvLabel}>Assigned Reviewer</p>
                <p className={styles.kvValue}>
                  {escalation.assigned_reviewer_id ?? "Unassigned"}
                </p>
              </div>
              <div>
                <p className={styles.kvLabel}>Created</p>
                <p className={styles.kvValue}>
                  {formatIsoDate(escalation.created_at)}
                </p>
              </div>
              <div>
                <p className={styles.kvLabel}>Acknowledged</p>
                <p className={styles.kvValue}>
                  {escalation.acknowledged_at
                    ? formatIsoDate(escalation.acknowledged_at)
                    : "Not yet acknowledged"}
                </p>
              </div>
              <div>
                <p className={styles.kvLabel}>Resolved / Dismissed</p>
                <p className={styles.kvValue}>
                  {escalation.resolved_at
                    ? formatIsoDate(escalation.resolved_at)
                    : "Pending"}
                </p>
              </div>
              <div className={styles.fullSpan}>
                <p className={styles.kvLabel}>Escalation Reason</p>
                <p className={styles.kvValue}>{escalation.escalation_reason}</p>
              </div>
              {escalation.resolution_notes ? (
                <div className={styles.fullSpan}>
                  <p className={styles.kvLabel}>Reviewer Notes</p>
                  <p className={styles.kvValue}>{escalation.resolution_notes}</p>
                </div>
              ) : null}
            </div>
          </Card>

          <Card
            title="Policy References"
            subtitle="Policy documents cited prior to escalation."
          >
            {escalation.policy_references.length > 0 ? (
              <div className={styles.metaChipList}>
                {escalation.policy_references.map((ref) => (
                  <span key={ref} className={styles.metaChip}>
                    {ref}
                  </span>
                ))}
              </div>
            ) : (
              <p className={styles.mutedText}>
                No policy references were attached to this escalation.
              </p>
            )}
          </Card>

          <Card
            title="Audit History"
            subtitle="Chronological, append-only escalation lifecycle events."
          >
            {escalation.audit_events.length === 0 ? (
              <EmptyState
                title="No audit events recorded."
                description="Lifecycle events will appear here as actions occur."
              />
            ) : (
              <ol className={styles.list}>
                {escalation.audit_events.map((event) => (
                  <li key={event.event_id} className={styles.listItem}>
                    <div className={styles.itemPrimary}>
                      <span>{formatEscalationCategory(event.event_type)}</span>
                      <span className={styles.itemMeta}>
                        Actor: {event.actor_type}
                        {event.actor_id ? ` (${event.actor_id})` : ""} ·{" "}
                        {formatIsoDate(event.created_at)}
                      </span>
                    </div>
                  </li>
                ))}
              </ol>
            )}
          </Card>
        </div>

        <aside className={styles.stickyAside} aria-label="Reviewer actions">
          <Card
            title="Reviewer Actions"
            subtitle="Triage this escalation. Resolving or dismissing does not approve or execute refunds."
          >
            {!isActive ? (
              <div className={styles.stack}>
                <p className={styles.mutedText}>
                  This escalation is in terminal status{" "}
                  <strong>{formatStatusLabel(escalation.status)}</strong>. No further lifecycle
                  actions are available.
                </p>
                <Link
                  to={`/reviewer/workflows/${getWorkflowRouteId(
                    escalation.workflow_reference,
                    escalation.thread_id,
                  )}`}
                  className={buttonClassName("secondary", "sm")}
                >
                  Inspect Workflow State
                </Link>
              </div>
            ) : (
              <div className={styles.stack}>
                <div className={styles.decisionActions}>
                  {isOpen ? (
                    <Button
                      variant="secondary"
                      disabled={isMutating}
                      onClick={() => void handleAcknowledge()}
                    >
                      <ShieldAlert size={16} aria-hidden="true" />
                      <span>
                        {acknowledgeMutation.isPending
                          ? "Acknowledging..."
                          : "Acknowledge"}
                      </span>
                    </Button>
                  ) : null}

                  <Button
                    variant="primary"
                    disabled={isMutating}
                    onClick={() => {
                      setActivePanel("resolve");
                      setResolveConfirmPending(false);
                      setDismissConfirmPending(false);
                      setFormValidationError(null);
                      setActionError(null);
                    }}
                  >
                    <CheckCircle2 size={16} aria-hidden="true" />
                    <span>Resolve</span>
                  </Button>

                  <Button
                    variant="danger"
                    disabled={isMutating}
                    onClick={() => {
                      setActivePanel("dismiss");
                      setResolveConfirmPending(false);
                      setDismissConfirmPending(false);
                      setFormValidationError(null);
                      setActionError(null);
                    }}
                  >
                    <XCircle size={16} aria-hidden="true" />
                    <span>Dismiss</span>
                  </Button>
                </div>

                {activePanel === "resolve" ? (
                  <form className={styles.decisionForm} onSubmit={handleResolvePrepare}>
                    <label htmlFor={resolveNoteId} className={styles.filterLabel}>
                      Resolution note (required)
                    </label>
                    <textarea
                      id={resolveNoteId}
                      className={styles.textarea}
                      rows={3}
                      maxLength={MAX_NOTE_LENGTH}
                      placeholder="Document how this escalation was resolved..."
                      value={resolutionNotes}
                      disabled={isMutating}
                      onChange={(e) => {
                        setResolutionNotes(e.target.value);
                        setResolveConfirmPending(false);
                        if (formValidationError) setFormValidationError(null);
                      }}
                    />
                    {formValidationError ? (
                      <p role="alert" className={styles.fieldError}>
                        {formValidationError}
                      </p>
                    ) : null}

                    {resolveConfirmPending ? (
                      <div role="region" aria-label="Confirm resolution" className={styles.stack}>
                        <p className={styles.mutedText}>
                          Confirm marking this escalation as{" "}
                          <strong>resolved</strong>? This action cannot be
                          undone.
                        </p>
                        <div className={styles.decisionActions}>
                          <Button
                            type="button"
                            variant="primary"
                            disabled={isMutating}
                            onClick={() => void handleResolveConfirm()}
                          >
                            {resolveMutation.isPending
                              ? "Resolving..."
                              : "Confirm Resolution"}
                          </Button>
                          <Button
                            type="button"
                            variant="ghost"
                            disabled={isMutating}
                            onClick={() => setResolveConfirmPending(false)}
                          >
                            Back
                          </Button>
                        </div>
                      </div>
                    ) : (
                      <div className={styles.decisionActions}>
                        <Button type="submit" variant="primary" disabled={isMutating}>
                          Continue to Confirm
                        </Button>
                        <Button
                          type="button"
                          variant="ghost"
                          disabled={isMutating}
                          onClick={() => {
                            setActivePanel("none");
                            setFormValidationError(null);
                          }}
                        >
                          Cancel
                        </Button>
                      </div>
                    )}
                  </form>
                ) : null}

                {activePanel === "dismiss" ? (
                  <form className={styles.decisionForm} onSubmit={handleDismissPrepare}>
                    <label htmlFor={dismissReasonId} className={styles.filterLabel}>
                      Dismissal reason (required)
                    </label>
                    <textarea
                      id={dismissReasonId}
                      className={styles.textarea}
                      rows={3}
                      maxLength={MAX_NOTE_LENGTH}
                      placeholder="Explain why this escalation is being dismissed..."
                      value={dismissReason}
                      disabled={isMutating}
                      onChange={(e) => {
                        setDismissReason(e.target.value);
                        setDismissConfirmPending(false);
                        if (formValidationError) setFormValidationError(null);
                      }}
                    />
                    {formValidationError ? (
                      <p role="alert" className={styles.fieldError}>
                        {formValidationError}
                      </p>
                    ) : null}

                    {dismissConfirmPending ? (
                      <div role="region" aria-label="Confirm dismissal" className={styles.stack}>
                        <p className={styles.mutedText}>
                          Confirm marking this escalation as{" "}
                          <strong>dismissed</strong>? This action cannot be
                          undone.
                        </p>
                        <div className={styles.decisionActions}>
                          <Button
                            type="button"
                            variant="danger"
                            disabled={isMutating}
                            onClick={() => void handleDismissConfirm()}
                          >
                            {dismissMutation.isPending
                              ? "Dismissing..."
                              : "Confirm Dismissal"}
                          </Button>
                          <Button
                            type="button"
                            variant="ghost"
                            disabled={isMutating}
                            onClick={() => setDismissConfirmPending(false)}
                          >
                            Back
                          </Button>
                        </div>
                      </div>
                    ) : (
                      <div className={styles.decisionActions}>
                        <Button type="submit" variant="danger" disabled={isMutating}>
                          Continue to Confirm
                        </Button>
                        <Button
                          type="button"
                          variant="ghost"
                          disabled={isMutating}
                          onClick={() => {
                            setActivePanel("none");
                            setFormValidationError(null);
                          }}
                        >
                          Cancel
                        </Button>
                      </div>
                    )}
                  </form>
                ) : null}
              </div>
            )}
          </Card>
        </aside>
      </div>
    </div>
  );
}
