import {
  AlertCircle,
  CheckCircle2,
  Clock,
  FileText,
  MessageSquare,
} from "lucide-react";
import { useId, useState, type FormEvent, type ReactNode } from "react";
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
  formatCustomerInvestigationSummary,
  formatCustomerText,
  formatEvidenceCheckLabel,
  formatIsoDate,
  formatMinorCurrency,
  formatResolutionType,
  formatWorkflowReference,
  getCustomerStageLabel,
  getWorkflowStatusDisplay,
} from "@/features/customer/customerFormatters";
import {
  useCustomerWorkflowDetail,
  useRespondToCustomerWorkflow,
} from "@/features/customer/useCustomerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type { CustomerWorkflowDetail, WorkflowStatus } from "@/types/api";
import styles from "./CustomerPages.module.css";

const MAX_RESPONSE_LENGTH = 2000;

export type StageStepState =
  | "done"
  | "active"
  | "upcoming"
  | "escalated"
  | "failed"
  | "needs_input"
  | "skipped";

export interface StageStep {
  key: string;
  label: string;
  state: StageStepState;
}

const PIPELINE_STAGES = [
  { key: "investigation", label: "Investigation" },
  { key: "policy", label: "Policy Assessment" },
  { key: "resolution", label: "Resolution" },
  { key: "awaiting_approval", label: "Human Review" },
  { key: "execution", label: "Execution" },
  { key: "verification", label: "Verification" },
] as const;

const INLINE_POLICY_TOKEN_RE = /(\*\*[^*]+\*\*|`[^`]+`)/g;

function renderInlinePolicyText(text: string): ReactNode[] {
  return text.split(INLINE_POLICY_TOKEN_RE).map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={idx}>{part.slice(1, -1)}</code>;
    }
    return part;
  });
}

function getPipelineStageIndex(stage: string): number {
  switch (stage) {
    case "investigation":
      return 0;
    case "policy":
      return 1;
    case "resolution":
    case "risk_assessment":
      return 2;
    case "awaiting_approval":
      return 3;
    case "execution":
      return 4;
    case "verification":
      return 5;
    case "completed":
      return 6;
    default:
      return -1;
  }
}

function getCompletedStageMask(workflow: CustomerWorkflowDetail): boolean[] {
  const hasProposal = workflow.proposed_resolution !== null;
  const hasCitations = (workflow.supporting_citations?.length ?? 0) > 0;
  const hasInvestigation =
    Boolean(workflow.investigation_summary) ||
    (workflow.verified_facts?.length ?? 0) > 0 ||
    hasCitations ||
    hasProposal;
  const hasPolicy = hasCitations || hasProposal;
  const hasVerification = workflow.verification_status !== null;

  return [
    hasInvestigation,
    hasPolicy,
    hasProposal,
    hasVerification,
    hasVerification,
    hasVerification,
  ];
}

function getStageStateLabel(state: StageStepState): string {
  switch (state) {
    case "done":
      return "Completed";
    case "active":
      return "In Progress";
    case "escalated":
      return "Escalated";
    case "failed":
      return "Failed";
    case "needs_input":
      return "Input Required";
    case "skipped":
      return "Not Required";
    case "upcoming":
      return "Pending";
  }
}

export function buildWorkflowStages(workflow: CustomerWorkflowDetail): StageStep[] {
  const stage = workflow.current_stage;
  const status = workflow.workflow_status;
  const stageIndex = getPipelineStageIndex(stage);
  const completedMask = getCompletedStageMask(workflow);

  if (status === "completed") {
    const allCompleted = workflow.verification_status !== null || stage === "verification";
    return PIPELINE_STAGES.map((item, idx) => ({
      ...item,
      state: allCompleted || idx < 3 ? "done" : "skipped",
    }));
  }

  if (status === "escalated") {
    const hasPriorProgress =
      completedMask[0] || completedMask[1] || completedMask[2];
    const steps: StageStep[] = PIPELINE_STAGES.map((item, idx) => {
      const isDone =
        stageIndex > 0 && stageIndex < PIPELINE_STAGES.length
          ? idx < stageIndex
          : completedMask[idx];
      if (isDone) {
        return { ...item, state: "done" };
      }
      return {
        ...item,
        state: hasPriorProgress ? "skipped" : "upcoming",
      };
    });
    steps.push({
      key: "escalation",
      label: "Escalation",
      state: "escalated",
    });
    return steps;
  }

  if (status === "failed") {
    if (stageIndex >= 0 && stageIndex < PIPELINE_STAGES.length) {
      return PIPELINE_STAGES.map((item, idx) => {
        if (idx < stageIndex) return { ...item, state: "done" };
        if (idx === stageIndex) return { ...item, state: "failed" };
        return { ...item, state: "upcoming" };
      });
    }
    const steps: StageStep[] = PIPELINE_STAGES.map((item, idx) => ({
      ...item,
      state: completedMask[idx] ? "done" : "upcoming",
    }));
    steps.push({
      key: "failed",
      label: "Stopped",
      state: "failed",
    });
    return steps;
  }

  if (status === "rejected") {
    const rejectIndex = stageIndex >= 0 && stageIndex < PIPELINE_STAGES.length ? stageIndex : 3;
    return PIPELINE_STAGES.map((item, idx) => {
      if (idx < rejectIndex) return { ...item, state: "done" };
      if (idx === rejectIndex) return { ...item, state: "failed" };
      return { ...item, state: "upcoming" };
    });
  }

  if (status === "needs_information" || workflow.needs_information) {
    const inputIndex =
      stageIndex >= 0 && stageIndex < PIPELINE_STAGES.length
        ? stageIndex
        : workflow.proposed_resolution !== null
          ? 2
          : 0;
    return PIPELINE_STAGES.map((item, idx) => {
      if (idx < inputIndex) return { ...item, state: "done" };
      if (idx === inputIndex) return { ...item, state: "needs_input" };
      return { ...item, state: "upcoming" };
    });
  }

  const activeIndex = stageIndex >= 0 ? stageIndex : 0;
  return PIPELINE_STAGES.map((item, idx) => {
    if (idx < activeIndex) return { ...item, state: "done" };
    if (idx === activeIndex && stage !== "completed") return { ...item, state: "active" };
    return { ...item, state: "upcoming" };
  });
}

function getResolutionExecutionBadge(workflow: CustomerWorkflowDetail): {
  label: string;
  variant: "info" | "success" | "warning" | "danger" | "neutral";
} {
  if (workflow.final_outcome === "return_rejection_finalized") {
    return { label: "Final Decision — Request Declined", variant: "danger" };
  }
  if (workflow.verification_status) {
    return {
      label: `Verified (${workflow.verification_status})`,
      variant: workflow.verification_status === "succeeded" ? "success" : "info",
    };
  }
  if (workflow.workflow_status === "escalated") {
    return workflow.proposed_resolution
      ? { label: "Escalation Recommendation (Not Executed)", variant: "warning" }
      : { label: "Escalated — No Proposal", variant: "warning" };
  }
  if (workflow.workflow_status === "awaiting_approval") {
    return { label: "Proposal — Pending Human Approval", variant: "warning" };
  }
  if (workflow.workflow_status === "rejected") {
    return { label: "Proposal — Rejected", variant: "danger" };
  }
  return { label: "Proposed Resolution (Not Executed)", variant: "neutral" };
}

function getNextStepGuidance(status: WorkflowStatus): string {
  switch (status) {
    case "needs_information":
      return "Please submit the requested clarification details using the form so ResolveAI can resume processing your case.";
    case "awaiting_approval":
      return "Your resolution proposal is currently in human review. No further action is needed from you right now.";
    case "running":
    case "interrupted":
      return "ResolveAI is actively processing your request through investigation and policy checks.";
    case "pending_verification":
      return "The approved action is being verified against persisted transaction state.";
    case "completed":
      return "This support request has completed. Review the resolution and verification summary for final details.";
    case "escalated":
      return "This request has been escalated for specialist handling.";
    case "rejected":
      return "The proposed resolution was rejected during review. Check the request details or submit a new request if needed.";
    case "failed":
      return "Processing encountered an error. You may submit a new support request or reference this ID when contacting support.";
  }
}

export function CustomerRequestDetailPage() {
  const { threadId } = useParams<{ threadId: string }>();
  const responseInputId = useId();

  const detailQuery = useCustomerWorkflowDetail(threadId);
  const respondMutation = useRespondToCustomerWorkflow(threadId);

  const [responseText, setResponseText] = useState("");
  const [validationError, setValidationError] = useState<string | undefined>();
  const [respondError, setRespondError] = useState<{
    message: string;
    correlationId: string | null;
  } | null>(null);

  if (detailQuery.isLoading) {
    return <LoadingState label="Loading support request details..." />;
  }

  if (detailQuery.error) {
    const apiErr =
      detailQuery.error instanceof ApiClientError ? detailQuery.error : null;
    const title =
      apiErr?.status === 403
        ? "Access denied"
        : apiErr?.status === 404
          ? "Request not found"
          : "Unable to load support request";
    const message =
      apiErr?.status === 403
        ? "You do not have permission to view this support request."
        : apiErr?.status === 404
          ? "This support request could not be found."
          : apiErr?.message ?? "An unexpected error occurred.";

    return (
      <Card
        title="Support Request"
        actions={
          <Link
            to="/customer/requests"
            className={buttonClassName("secondary", "sm")}
          >
            Back to Requests
          </Link>
        }
      >
        <ErrorState
          title={title}
          message={message}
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

  const workflow = detailQuery.data;
  if (!workflow) {
    return null;
  }

  const statusDisplay = getWorkflowStatusDisplay(workflow.workflow_status);
  const stages = buildWorkflowStages(workflow);
  const proposal = workflow.proposed_resolution;
  const resolutionBadge = getResolutionExecutionBadge(workflow);
  const verifiedFacts = workflow.verified_facts ?? [];
  const evidenceRefs = workflow.evidence_references ?? [];
  const citations =
    workflow.supporting_citations && workflow.supporting_citations.length > 0
      ? workflow.supporting_citations
      : proposal?.supporting_citations ?? [];

  async function submitClarification() {
    if (respondMutation.isPending) return;
    const trimmed = responseText.trim();
    if (!trimmed) {
      setValidationError("Please enter your response before submitting.");
      return;
    }
    if (trimmed.length > MAX_RESPONSE_LENGTH) {
      setValidationError(
        `Response must not exceed ${MAX_RESPONSE_LENGTH} characters.`,
      );
      return;
    }

    setValidationError(undefined);
    setRespondError(null);
    try {
      await respondMutation.mutateAsync({ response_text: trimmed });
      setResponseText("");
    } catch (err) {
      if (err instanceof ApiClientError) {
        setRespondError({
          message: err.message,
          correlationId: err.correlationId,
        });
      } else {
        setRespondError({
          message: "Unable to submit your response. Please try again.",
          correlationId: null,
        });
      }
    }
  }

  function handleRespondSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitClarification();
  }

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Support Request"
        title={formatWorkflowReference(
          workflow.workflow_reference,
          workflow.thread_id,
          "Support Request #",
        )}
        description={`Current stage: ${getCustomerStageLabel(workflow.current_stage)}`}
        actions={
          <div className={styles.itemActions}>
            <Badge variant={statusDisplay.variant}>{statusDisplay.label}</Badge>
            <Link
              to="/customer/requests"
              className={buttonClassName("secondary", "sm")}
            >
              Back to Requests
            </Link>
          </div>
        }
      />

      <div className={styles.splitLayout}>
        <div className={styles.stack}>
          <Card
            title="Workflow Progress"
            subtitle="Current stage based on persisted workflow state."
          >
            <ol className={styles.timeline} aria-label="Workflow progress">
              {stages.map((step) => (
                <li
                  key={step.key}
                  className={[
                    styles.timelineStep,
                    step.state === "done" ? styles.timelineStepDone : "",
                    step.state === "active" ? styles.timelineStepActive : "",
                    step.state === "escalated" || step.state === "needs_input"
                      ? styles.timelineStepWarning
                      : "",
                    step.state === "failed" ? styles.timelineStepDanger : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                >
                  <span className={styles.timelineLabel}>
                    {step.state === "done" ? (
                      <CheckCircle2
                        size={13}
                        aria-hidden="true"
                        className={styles.inlineIcon}
                      />
                    ) : step.state === "escalated" ||
                      step.state === "failed" ||
                      step.state === "needs_input" ? (
                      <AlertCircle
                        size={13}
                        aria-hidden="true"
                        className={styles.inlineIcon}
                      />
                    ) : (
                      <Clock
                        size={13}
                        aria-hidden="true"
                        className={styles.inlineIcon}
                      />
                    )}
                    {step.label}
                  </span>
                  <span className={styles.timelineState}>
                    {getStageStateLabel(step.state)}
                  </span>
                </li>
              ))}
            </ol>
          </Card>

          {workflow.workflow_status === "needs_information" ? (
            <Card
              title="Additional Information Needed"
              subtitle="Please provide the requested details so ResolveAI can continue."
              actions={<Badge variant="warning">Action Needed</Badge>}
            >
              <form onSubmit={handleRespondSubmit} noValidate className={styles.form}>
                {proposal && proposal.missing_information.length > 0 ? (
                  <ul className={styles.list}>
                    {proposal.missing_information.map((item, idx) => (
                      <li key={idx} className={styles.listItem}>
                        <span className={styles.itemMeta}>
                          <MessageSquare
                            size={14}
                            aria-hidden="true"
                            className={styles.inlineIcon}
                          />{" "}
                          {formatCustomerText(item)}
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : null}

                {respondError ? (
                  <ErrorState
                    title="Could not submit clarification"
                    message={respondError.message}
                    correlationId={respondError.correlationId}
                  />
                ) : null}

                <div className={styles.fieldGroup}>
                  <label htmlFor={responseInputId} className={styles.fieldLabel}>
                    Your Response
                  </label>
                  <textarea
                    id={responseInputId}
                    name="response_text"
                    className={[
                      styles.textarea,
                      validationError ? styles.inputInvalid : "",
                    ]
                      .filter(Boolean)
                      .join(" ")}
                    placeholder="Enter the requested information..."
                    value={responseText}
                    maxLength={MAX_RESPONSE_LENGTH}
                    disabled={respondMutation.isPending}
                    aria-invalid={validationError ? true : undefined}
                    onChange={(e) => {
                      setResponseText(e.target.value);
                      if (validationError) setValidationError(undefined);
                    }}
                  />
                  <div className={styles.fieldFooter}>
                    {validationError ? (
                      <p className={styles.fieldError} role="alert">
                        {validationError}
                      </p>
                    ) : (
                      <span>Your response will resume the support review.</span>
                    )}
                    <span>
                      {responseText.length} / {MAX_RESPONSE_LENGTH}
                    </span>
                  </div>
                </div>

                <div className={styles.formActions}>
                  <Button
                    type="submit"
                    variant="primary"
                    loading={respondMutation.isPending}
                    disabled={respondMutation.isPending}
                  >
                    {respondMutation.isPending ? "Submitting..." : "Submit Clarification"}
                  </Button>
                </div>
              </form>
            </Card>
          ) : null}

          <Card
            title="Investigation Summary"
            subtitle="Verified findings from order and account checks."
          >
            {workflow.investigation_summary || verifiedFacts.length > 0 ? (
              <div className={styles.stack}>
                {workflow.investigation_summary ? (
                  <p className={styles.bodyText}>
                    {formatCustomerText(
                      formatCustomerInvestigationSummary(workflow.investigation_summary),
                    )}
                  </p>
                ) : null}
                {verifiedFacts.length > 0 ? (
                  <ul className={styles.list}>
                    {verifiedFacts.map((fact, idx) => (
                      <li key={idx} className={styles.listItem}>
                        <span className={styles.itemMeta}>
                          {formatCustomerText(fact)}
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : null}
                {evidenceRefs.length > 0 ? (
                  <p className={styles.itemMeta}>
                    Verified checks:{" "}
                    {Array.from(
                      new Set(
                        evidenceRefs.map((ref) =>
                          formatEvidenceCheckLabel(ref.tool_name),
                        ),
                      ),
                    ).join(", ")}
                  </p>
                ) : null}
              </div>
            ) : (
              <p className={styles.mutedText}>
                Investigation findings are not available yet.
              </p>
            )}
          </Card>

          <Card
            title="Proposed Resolution"
            actions={
              <Badge variant={resolutionBadge.variant}>
                {resolutionBadge.label}
              </Badge>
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
                    <p className={styles.kvValue}>
                      {formatCustomerText(proposal.proposed_action)}
                    </p>
                  </div>
                  {proposal.estimated_refund_minor != null && proposal.currency ? (
                    <div>
                      <p className={styles.kvLabel}>Estimated Refund Amount</p>
                      <p className={styles.kvValue}>
                        {formatMinorCurrency(
                          proposal.estimated_refund_minor,
                          proposal.currency,
                        )}
                      </p>
                    </div>
                  ) : null}
                </div>
                <div>
                  <p className={styles.kvLabel}>Explanation</p>
                  <p className={styles.kvValue}>
                    {formatCustomerText(proposal.explanation)}
                  </p>
                </div>
              </div>
            ) : (
              <p className={styles.mutedText}>
                {workflow.workflow_status === "escalated"
                  ? "This request was escalated directly for human specialist review without generating an automated resolution proposal."
                  : "No resolution proposal has been generated yet."}
              </p>
            )}
          </Card>

          <Card
            title="Policy Evidence"
            subtitle="Policy citations referenced for this request."
          >
            {citations.length > 0 ? (
              <ul className={styles.list}>
                {citations.map((cit, idx) => (
                  <li key={`${cit.policy_id}-${idx}`} className={styles.listItem}>
                    <div className={styles.itemPrimary}>
                      <span className={styles.itemTitle}>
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
                        <span className={styles.itemMeta}>
                          {renderInlinePolicyText(cit.supporting_text)}
                        </span>
                      ) : null}
                    </div>
                  </li>
                ))}
              </ul>
            ) : (
              <p className={styles.mutedText}>
                No policy citations attached to this workflow yet.
              </p>
            )}
          </Card>
        </div>

        <aside className={styles.stickyAside} aria-label="Request metadata and next steps">
          <Card title="Request Details">
            <div className={styles.kvGrid}>
              <div className={styles.fullSpan}>
                <p className={styles.kvLabel}>Reference ID</p>
                <p className={`${styles.kvValue} mono`}>
                  {formatWorkflowReference(
                    workflow.workflow_reference,
                    workflow.thread_id,
                    "",
                  )}
                </p>
              </div>
              <div>
                <p className={styles.kvLabel}>Started</p>
                <p className={styles.kvValue}>{formatIsoDate(workflow.started_at)}</p>
              </div>
              <div>
                <p className={styles.kvLabel}>Last Updated</p>
                <p className={styles.kvValue}>{formatIsoDate(workflow.updated_at)}</p>
              </div>
              {workflow.customer_request ? (
                <div className={styles.fullSpan}>
                  <p className={styles.kvLabel}>Original Request</p>
                  <p className={styles.kvValue}>{workflow.customer_request}</p>
                </div>
              ) : null}
              {workflow.final_outcome === "return_rejection_finalized" ? (
                <div className={styles.fullSpan}>
                  <p className={styles.kvLabel}>Decision</p>
                  <p className={styles.kvValue}>
                    A support reviewer confirmed this request is not eligible. No payment
                    action was taken.
                    {workflow.final_outcome_explanation
                      ? ` ${formatCustomerText(workflow.final_outcome_explanation)}`
                      : ""}
                  </p>
                </div>
              ) : null}
              {workflow.escalation_reason ? (
                <div className={styles.fullSpan}>
                  <p className={styles.kvLabel}>Escalation Note</p>
                  <p className={styles.kvValue}>
                    {formatCustomerText(workflow.escalation_reason)}
                  </p>
                </div>
              ) : null}
              {workflow.verification_status ? (
                <div className={styles.fullSpan}>
                  <p className={styles.kvLabel}>Verification Status</p>
                  <p className={styles.kvValue}>{workflow.verification_status}</p>
                </div>
              ) : null}
            </div>
          </Card>

          <Card title="What Happens Next">
            <p className={styles.mutedText}>
              {getNextStepGuidance(workflow.workflow_status)}
            </p>
          </Card>
        </aside>
      </div>
    </div>
  );
}
