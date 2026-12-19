import { CheckCircle2, FileText, ShieldAlert, XCircle } from "lucide-react";
import { useId, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import {
  Badge,
  Button,
  buttonClassName,
  Card,
  ErrorState,
  LoadingState,
  PageHeader,
} from "@/components";
import {
  formatIsoDate,
  formatMinorCurrency,
  formatResolutionType,
  formatWorkflowReference,
  getCustomerStageLabel,
  getWorkflowStatusDisplay,
} from "@/features/customer/customerFormatters";
import {
  getApprovalStatusVariant,
  getRiskLevelVariant,
  getWorkflowRouteId,
  formatStatusLabel,
} from "@/features/reviewer/reviewerFormatters";
import {
  useApproveReviewerWorkflow,
  useRejectReviewerWorkflow,
  useReviewerWorkflowDetail,
} from "@/features/reviewer/useReviewerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type { ReviewerWorkflowDetail } from "@/types/api";
import styles from "./ReviewerPages.module.css";

const MAX_COMMENT_LENGTH = 1000;

function getLifecycleStateLabel(workflow: ReviewerWorkflowDetail): {
  label: string;
  variant: "info" | "success" | "warning" | "danger" | "neutral";
} {
  if (workflow.execution_status?.executed) {
    return {
      label: `Executed (${formatStatusLabel(workflow.execution_status.verification_status)})`,
      variant:
        workflow.execution_status.verification_status === "succeeded"
          ? "success"
          : "info",
    };
  }
  if (workflow.approval_status === "approved") {
    return { label: "Approved (Not Yet Executed)", variant: "info" };
  }
  if (workflow.approval_status === "rejected") {
    return { label: "Rejected (No Execution)", variant: "danger" };
  }
  if (workflow.approval_status === "pending") {
    return { label: "Proposed — Awaiting Approval", variant: "warning" };
  }
  return { label: "Proposed", variant: "neutral" };
}

export function ReviewerWorkflowDetailPage() {
  const { threadId } = useParams<{ threadId: string }>();
  const approveCommentId = useId();
  const rejectReasonId = useId();

  const detailQuery = useReviewerWorkflowDetail(threadId);
  const approveMutation = useApproveReviewerWorkflow(threadId);
  const rejectMutation = useRejectReviewerWorkflow(threadId);

  const [activeDecisionPanel, setActiveDecisionPanel] = useState<
    "none" | "approve" | "reject"
  >("none");
  const [approveComments, setApproveComments] = useState("");
  const [rejectReason, setRejectReason] = useState("");
  const [rejectValidationError, setRejectValidationError] = useState<string | undefined>();
  const [decisionError, setDecisionError] = useState<{
    message: string;
    correlationId: string | null;
  } | null>(null);
  const [decisionNotice, setDecisionNotice] = useState<string | null>(null);

  if (detailQuery.isLoading) {
    return <LoadingState label="Loading workflow details..." />;
  }

  if (detailQuery.error) {
    const apiErr =
      detailQuery.error instanceof ApiClientError ? detailQuery.error : null;
    const conflictWfRef =
      apiErr?.workflowReference ??
      (threadId?.toUpperCase().startsWith("WF-") ? threadId.toUpperCase() : null);
    const isCheckpointMissing = apiErr?.status === 409;
    const title =
      apiErr?.status === 403
        ? "Access denied"
        : isCheckpointMissing
          ? conflictWfRef
            ? `Workflow ${conflictWfRef} — Checkpoint Unavailable`
            : "Workflow — Checkpoint Unavailable"
          : apiErr?.status === 404
            ? "Workflow not found"
            : "Unable to load workflow";
    const message = isCheckpointMissing
      ? "This workflow's approval record exists, but its execution checkpoint is missing. It cannot be inspected, approved, or executed."
      : (apiErr?.message ?? "An unexpected error occurred.");

    return (
      <Card
        title="Workflow Review"
        actions={
          <Link
            to="/reviewer/queue"
            className={buttonClassName("secondary", "sm")}
          >
            Back to Queue
          </Link>
        }
      >
        <ErrorState
          title={title}
          message={message}
          correlationId={apiErr?.correlationId}
          onRetry={
            apiErr &&
            (apiErr.status === 403 ||
              apiErr.status === 404 ||
              apiErr.status === 409)
              ? undefined
              : () => void detailQuery.refetch()
          }
        />
      </Card>
    );
  }

  const workflow = detailQuery.data;
  if (!workflow) return null;

  const wfStatus = getWorkflowStatusDisplay(workflow.workflow_status);
  const lifecycleBadge = getLifecycleStateLabel(workflow);
  const proposal = workflow.proposed_resolution;
  const risk = workflow.risk_assessment;
  const isHighRisk = risk?.risk_level.toLowerCase() === "high";
  const canDecide =
    workflow.approval_status === "pending" &&
    workflow.workflow_status === "awaiting_approval" &&
    workflow.approval_id !== null;
  const isMutating = approveMutation.isPending || rejectMutation.isPending;

  async function handleConfirmApprove() {
    if (isMutating) return;
    setDecisionError(null);
    setDecisionNotice(null);

    const trimmed = approveComments.trim();
    try {
      await approveMutation.mutateAsync(
        trimmed ? { comments: trimmed } : {},
      );
      setActiveDecisionPanel("none");
      setApproveComments("");
      setDecisionNotice("Workflow approved and resumed.");
    } catch (err) {
      if (err instanceof ApiClientError) {
        setDecisionError({
          message: err.message,
          correlationId: err.correlationId,
        });
      } else {
        setDecisionError({
          message: "Unable to approve workflow.",
          correlationId: null,
        });
      }
    }
  }

  async function handleConfirmReject(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (isMutating) return;

    const trimmed = rejectReason.trim();
    if (!trimmed) {
      setRejectValidationError("A rejection reason is required.");
      return;
    }
    if (trimmed.length > MAX_COMMENT_LENGTH) {
      setRejectValidationError(
        `Reason must not exceed ${MAX_COMMENT_LENGTH} characters.`,
      );
      return;
    }

    setRejectValidationError(undefined);
    setDecisionError(null);
    setDecisionNotice(null);

    try {
      await rejectMutation.mutateAsync({ reason: trimmed });
      setActiveDecisionPanel("none");
      setRejectReason("");
      setDecisionNotice("Workflow rejected. No financial action was executed.");
    } catch (err) {
      if (err instanceof ApiClientError) {
        setDecisionError({
          message: err.message,
          correlationId: err.correlationId,
        });
      } else {
        setDecisionError({
          message: "Unable to reject workflow.",
          correlationId: null,
        });
      }
    }
  }

  const isNonExecutableProposal =
    proposal !== null && proposal.resolution_type !== "refund";
  const uniqueCitations = Array.from(
    new Map(
      workflow.policy_citations.map((cit) => [
        `${cit.policy_id}|${cit.section_title ?? ""}|${cit.version ?? ""}|${cit.supporting_text ?? ""}`,
        cit,
      ]),
    ).values(),
  );

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Workflow Review"
        title={formatWorkflowReference(
          workflow.workflow_reference,
          workflow.thread_id,
          "Workflow #",
        )}
        description={`Customer #${workflow.customer_id}${
          workflow.customer_name ? ` (${workflow.customer_name})` : ""
        } · Stage: ${getCustomerStageLabel(workflow.current_stage)}`}
        actions={
          <div className={styles.itemActions}>
            <Badge variant={wfStatus.variant}>{wfStatus.label}</Badge>
            {workflow.approval_status ? (
              <Badge variant={getApprovalStatusVariant(workflow.approval_status)}>
                Approval: {formatStatusLabel(workflow.approval_status)}
              </Badge>
            ) : null}
            <Link
              to={`/reviewer/workflows/${getWorkflowRouteId(
                workflow.workflow_reference,
                workflow.thread_id,
              )}/audit`}
              className={buttonClassName("secondary", "sm")}
            >
              Audit History
            </Link>
            <Link
              to="/reviewer/queue"
              className={buttonClassName("ghost", "sm")}
            >
              Back to Queue
            </Link>
          </div>
        }
      />

      {isHighRisk ? (
        <div className={styles.highRiskBanner} role="note">
          <ShieldAlert size={18} aria-hidden="true" />
          <span>
            High-Risk Workflow — Carefully verify evidence before authorizing.
          </span>
        </div>
      ) : null}

      {decisionNotice ? (
        <div className={styles.successBanner} role="status">
          {decisionNotice}
        </div>
      ) : null}

      <div className={styles.splitLayout}>
        <div className={styles.stack}>
          <Card title="Customer Request & Workflow Metadata">
            <div className={styles.kvGrid}>
              <div>
                <p className={styles.kvLabel}>Started</p>
                <p className={styles.kvValue}>{formatIsoDate(workflow.started_at)}</p>
              </div>
              <div>
                <p className={styles.kvLabel}>Last Updated</p>
                <p className={styles.kvValue}>{formatIsoDate(workflow.updated_at)}</p>
              </div>
              <div className={styles.fullSpan}>
                <p className={styles.kvLabel}>Original Customer Request</p>
                <p className={styles.kvValue}>
                  {workflow.customer_request ?? "Not available"}
                </p>
              </div>
              {workflow.escalation_reason ? (
                <div className={styles.fullSpan}>
                  <p className={styles.kvLabel}>Escalation Reason</p>
                  <p className={styles.kvValue}>{workflow.escalation_reason}</p>
                </div>
              ) : null}
            </div>
          </Card>

          <Card
            title="Investigation"
            subtitle="Facts established from persisted order and payment records."
            actions={<Badge variant="success">Verified Evidence</Badge>}
          >
            {workflow.investigation_summary || workflow.verified_facts.length > 0 ? (
              <div className={styles.stack}>
                {workflow.investigation_summary ? (
                  <p className={styles.bodyText}>{workflow.investigation_summary}</p>
                ) : null}
                {workflow.verified_facts.length > 0 ? (
                  <ul className={styles.list}>
                    {workflow.verified_facts.map((fact, idx) => (
                      <li key={idx} className={styles.listItem}>
                        <span className={styles.itemMeta}>{fact}</span>
                      </li>
                    ))}
                  </ul>
                ) : null}
              </div>
            ) : (
              <p className={styles.mutedText}>
                No investigation findings recorded yet.
              </p>
            )}
          </Card>

          <Card
            title="Policy Assessment"
            subtitle="Retrieved policy citations."
            actions={<Badge variant="info">Policy Citations</Badge>}
          >
            {uniqueCitations.length > 0 ? (
              <ul className={styles.list}>
                {uniqueCitations.map((cit, idx) => (
                  <li key={`${cit.policy_id}-${idx}`} className={styles.listItem}>
                    <div className={styles.itemPrimary}>
                      <span className={styles.mono}>
                        <FileText
                          size={14}
                          aria-hidden="true"
                          className={styles.inlineIcon}
                        />
                        {cit.policy_title} ({cit.policy_id})
                      </span>
                      <span className={styles.itemMeta}>
                        {cit.section_title
                          ? `Section: ${cit.section_title}`
                          : "General"}
                        {cit.version ? ` · Version ${cit.version}` : ""}
                      </span>
                      {cit.supporting_text ? (
                        <span className={styles.itemMeta}>{cit.supporting_text}</span>
                      ) : null}
                    </div>
                  </li>
                ))}
              </ul>
            ) : (
              <p className={styles.mutedText}>
                Policy evidence unavailable or undetermined.
              </p>
            )}
          </Card>

          <Card
            title="Proposed Resolution & Execution State"
            subtitle="Distinguishes model-proposed action from verified execution outcomes."
            actions={
              <Badge variant={lifecycleBadge.variant}>{lifecycleBadge.label}</Badge>
            }
          >
            {proposal ? (
              <div className={styles.stack}>
                <div className={styles.kvGrid}>
                  <div>
                    <p className={styles.kvLabel}>Resolution Type</p>
                    <p className={styles.kvValue}>
                      {formatResolutionType(proposal.resolution_type)}
                    </p>
                  </div>
                  <div>
                    <p className={styles.kvLabel}>Proposed Action</p>
                    <p className={styles.kvValue}>{proposal.proposed_action}</p>
                  </div>
                  {proposal.estimated_refund_minor != null && proposal.currency ? (
                    <div>
                      <p className={styles.kvLabel}>Proposed Refund Amount</p>
                      <p className={styles.kvValue}>
                        {formatMinorCurrency(
                          proposal.estimated_refund_minor,
                          proposal.currency,
                        )}
                      </p>
                    </div>
                  ) : null}
                  <div className={styles.fullSpan}>
                    <p className={styles.kvLabel}>Explanation</p>
                    <p className={styles.kvValue}>{proposal.explanation}</p>
                  </div>
                </div>

                {workflow.execution_status ? (
                  <div className={styles.kvGrid}>
                    <div>
                      <p className={styles.kvLabel}>Execution Outcome</p>
                      <p className={styles.kvValue}>
                        {workflow.execution_status.executed
                          ? "Executed"
                          : "Not executed"}{" "}
                        · {workflow.execution_status.message}
                      </p>
                    </div>
                    <div>
                      <p className={styles.kvLabel}>Verification Status</p>
                      <p className={styles.kvValue}>
                        {formatStatusLabel(workflow.execution_status.verification_status)}
                      </p>
                    </div>
                  </div>
                ) : null}
              </div>
            ) : (
              <p className={styles.mutedText}>
                No resolution proposal available.
              </p>
            )}
          </Card>

          <Card
            title="Deterministic Risk Assessment"
            subtitle="Rule-based risk evaluation."
            actions={
              risk ? (
                <Badge variant={getRiskLevelVariant(risk.risk_level)}>
                  {risk.risk_level} risk
                </Badge>
              ) : null
            }
          >
            {risk ? (
              <div className={styles.stack}>
                <div className={styles.kvGrid}>
                  <div>
                    <p className={styles.kvLabel}>Human Approval Required</p>
                    <p className={styles.kvValue}>
                      {risk.human_approval_required ? "Yes" : "No"}
                    </p>
                  </div>
                  <div>
                    <p className={styles.kvLabel}>Automatic Execution Allowed</p>
                    <p className={styles.kvValue}>
                      {risk.automatic_execution_allowed ? "Yes" : "No"}
                    </p>
                  </div>
                  <div className={styles.fullSpan}>
                    <p className={styles.kvLabel}>Assessment Explanation</p>
                    <p className={styles.kvValue}>{risk.explanation}</p>
                  </div>
                </div>
                {risk.risk_factors.length > 0 ? (
                  <ul className={styles.list}>
                    {risk.risk_factors.map((factor, idx) => (
                      <li key={idx} className={styles.listItem}>
                        <span className={styles.itemMeta}>{factor}</span>
                      </li>
                    ))}
                  </ul>
                ) : null}
              </div>
            ) : (
              <p className={styles.mutedText}>Risk assessment not available.</p>
            )}
          </Card>
        </div>

        <aside className={styles.stickyAside} aria-label="Reviewer decision workspace">
          <Card
            title="Authorization Summary"
            subtitle="Current approval state and action scope."
          >
            <div className={styles.stack}>
              <div className={styles.kvGrid}>
                <div>
                  <p className={styles.kvLabel}>Approval Status</p>
                  <p className={styles.kvValue}>
                    {workflow.approval_status ?? "None"}
                  </p>
                </div>
                <div>
                  <p className={styles.kvLabel}>Risk Level</p>
                  <p className={styles.kvValue}>
                    {risk?.risk_level ?? "Unknown"}
                  </p>
                </div>
                {proposal ? (
                  <div className={styles.fullSpan}>
                    <p className={styles.kvLabel}>Proposed Action</p>
                    <p className={styles.kvValue}>{proposal.proposed_action}</p>
                  </div>
                ) : null}
                {proposal?.estimated_refund_minor != null && proposal.currency ? (
                  <div className={styles.fullSpan}>
                    <p className={styles.kvLabel}>Financial Amount</p>
                    <p className={styles.kvValue}>
                      {formatMinorCurrency(
                        proposal.estimated_refund_minor,
                        proposal.currency,
                      )}
                    </p>
                  </div>
                ) : null}
              </div>

              {isNonExecutableProposal && proposal ? (
                <div className={styles.infoBanner}>
                  Manual follow-up only: automated execution does not support{" "}
                  <strong>{formatResolutionType(proposal.resolution_type)}</strong>.
                  Approving records your sign-off and routes this workflow to
                  specialist escalation with no payment or shipment action.
                </div>
              ) : null}

              <div className={styles.infoBanner}>
                Backend role and separation-of-duties checks are enforced on
                submission.
              </div>
            </div>
          </Card>

          {canDecide ? (
            <Card
              title="Reviewer Decision"
              subtitle="Authorize or reject this pending resolution."
            >
              <div className={styles.stack}>
                {decisionError ? (
                  <ErrorState
                    title="Decision failed"
                    message={decisionError.message}
                    correlationId={decisionError.correlationId}
                  />
                ) : null}

                {activeDecisionPanel === "none" ? (
                  <div className={styles.decisionActions}>
                    <Button
                      variant="primary"
                      disabled={isMutating}
                      onClick={() => {
                        setDecisionError(null);
                        setActiveDecisionPanel("approve");
                      }}
                    >
                      <CheckCircle2 size={16} aria-hidden="true" />
                      <span>Approve Resolution</span>
                    </Button>
                    <Button
                      variant="danger"
                      disabled={isMutating}
                      onClick={() => {
                        setDecisionError(null);
                        setActiveDecisionPanel("reject");
                      }}
                    >
                      <XCircle size={16} aria-hidden="true" />
                      <span>Reject Resolution</span>
                    </Button>
                  </div>
                ) : null}

                {activeDecisionPanel === "approve" ? (
                  <div
                    className={styles.decisionPanel}
                    role="region"
                    aria-label="Confirm approval"
                  >
                    <p className={styles.decisionPanelTitle}>
                      Confirm Approval
                    </p>
                    <p className={styles.decisionPanelSubtitle}>
                      Action: {proposal?.proposed_action ?? "Proposed resolution"}
                      {proposal?.estimated_refund_minor != null &&
                      proposal.currency
                        ? ` (${formatMinorCurrency(
                            proposal.estimated_refund_minor,
                            proposal.currency,
                          )})`
                        : ""}
                    </p>
                    {isNonExecutableProposal ? (
                      <p className={styles.mutedText}>
                        Approving will not execute an automated payment or
                        shipment action. It records reviewer sign-off and hands
                        this case off to specialist escalation.
                      </p>
                    ) : null}
                    <div>
                      <label
                        htmlFor={approveCommentId}
                        className={styles.filterLabel}
                      >
                        Reviewer Comments (Optional)
                      </label>
                      <textarea
                        id={approveCommentId}
                        className={styles.textarea}
                        maxLength={MAX_COMMENT_LENGTH}
                        disabled={isMutating}
                        placeholder="Optional approval notes..."
                        value={approveComments}
                        onChange={(e) => setApproveComments(e.target.value)}
                      />
                    </div>
                    <div className={styles.decisionActions}>
                      <Button
                        variant="primary"
                        loading={approveMutation.isPending}
                        disabled={isMutating}
                        onClick={() => void handleConfirmApprove()}
                      >
                        {approveMutation.isPending
                          ? "Approving..."
                          : "Confirm Approval"}
                      </Button>
                      <Button
                        variant="ghost"
                        disabled={isMutating}
                        onClick={() => setActiveDecisionPanel("none")}
                      >
                        Cancel
                      </Button>
                    </div>
                  </div>
                ) : null}

                {activeDecisionPanel === "reject" ? (
                  <form
                    onSubmit={handleConfirmReject}
                    noValidate
                    className={styles.decisionPanel}
                    role="region"
                    aria-label="Reject workflow"
                  >
                    <p className={styles.decisionPanelTitle}>
                      Reject Workflow
                    </p>
                    <div>
                      <label
                        htmlFor={rejectReasonId}
                        className={styles.filterLabel}
                      >
                        Rejection Reason (Required)
                      </label>
                      <textarea
                        id={rejectReasonId}
                        className={styles.textarea}
                        maxLength={MAX_COMMENT_LENGTH}
                        disabled={isMutating}
                        placeholder="Explain why this proposal is rejected..."
                        value={rejectReason}
                        onChange={(e) => {
                          setRejectReason(e.target.value);
                          if (rejectValidationError) {
                            setRejectValidationError(undefined);
                          }
                        }}
                      />
                      {rejectValidationError ? (
                        <p className={styles.fieldError} role="alert">
                          {rejectValidationError}
                        </p>
                      ) : null}
                    </div>
                    <div className={styles.decisionActions}>
                      <Button
                        type="submit"
                        variant="danger"
                        loading={rejectMutation.isPending}
                        disabled={isMutating}
                      >
                        {rejectMutation.isPending
                          ? "Rejecting..."
                          : "Confirm Rejection"}
                      </Button>
                      <Button
                        variant="ghost"
                        disabled={isMutating}
                        onClick={() => {
                          setActiveDecisionPanel("none");
                          setRejectValidationError(undefined);
                        }}
                      >
                        Cancel
                      </Button>
                    </div>
                  </form>
                ) : null}
              </div>
            </Card>
          ) : null}
        </aside>
      </div>
    </div>
  );
}
