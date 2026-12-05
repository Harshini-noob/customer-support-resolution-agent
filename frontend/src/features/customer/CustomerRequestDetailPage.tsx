import { CheckCircle2, Clock, FileText, MessageSquare } from "lucide-react";
import { useId, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { Badge, Button, Card, ErrorState, LoadingState } from "@/components";
import {
  formatIsoDate,
  formatMinorCurrency,
  getWorkflowStatusDisplay,
} from "@/features/customer/customerFormatters";
import {
  useCustomerWorkflowDetail,
  useRespondToCustomerWorkflow,
} from "@/features/customer/useCustomerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type { CustomerWorkflowDetail } from "@/types/api";
import styles from "./CustomerPages.module.css";

const MAX_RESPONSE_LENGTH = 2000;

interface StageStep {
  key: string;
  label: string;
  state: "done" | "active" | "upcoming";
}

function buildWorkflowStages(workflow: CustomerWorkflowDetail): StageStep[] {
  const stage = workflow.current_stage;
  const status = workflow.workflow_status;
  const hasVerification = workflow.verification_status !== null;

  const order = [
    { key: "investigation", label: "Investigation" },
    { key: "policy", label: "Policy Assessment" },
    { key: "resolution", label: "Resolution" },
    { key: "awaiting_approval", label: "Human Review" },
    { key: "execution", label: "Execution" },
    { key: "verification", label: "Verification" },
  ];

  let activeIndex = 0;
  if (stage === "investigation") activeIndex = 0;
  else if (stage === "policy") activeIndex = 1;
  else if (stage === "resolution" || stage === "risk_assessment") activeIndex = 2;
  else if (stage === "awaiting_approval") activeIndex = 3;
  else if (stage === "execution") activeIndex = 4;
  else if (stage === "verification") activeIndex = 5;
  else if (stage === "completed") {
    activeIndex = hasVerification ? 6 : 3;
  }

  return order.map((item, idx) => {
    if (status === "failed" || status === "escalated" || status === "rejected") {
      if (idx < activeIndex) return { ...item, state: "done" };
      if (idx === activeIndex) return { ...item, state: "active" };
      return { ...item, state: "upcoming" };
    }
    if (idx < activeIndex) return { ...item, state: "done" };
    if (idx === activeIndex && stage !== "completed") return { ...item, state: "active" };
    return { ...item, state: "upcoming" };
  });
}

function getResolutionExecutionBadge(workflow: CustomerWorkflowDetail): {
  label: string;
  variant: "info" | "success" | "warning" | "danger" | "neutral";
} {
  if (workflow.verification_status) {
    return {
      label: `Verified (${workflow.verification_status})`,
      variant: workflow.verification_status === "succeeded" ? "success" : "info",
    };
  }
  if (workflow.workflow_status === "awaiting_approval") {
    return { label: "Proposal — Pending Human Approval", variant: "warning" };
  }
  if (workflow.workflow_status === "rejected") {
    return { label: "Proposal — Rejected", variant: "danger" };
  }
  return { label: "Proposed Resolution (Not Executed)", variant: "neutral" };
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
          <Link to="/customer/requests">
            <Button variant="secondary" size="sm">
              Back to Requests
            </Button>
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
      <Card
        title={`Support Request #${workflow.thread_id}`}
        subtitle={`Current stage: ${workflow.current_stage}`}
        actions={
          <div className={styles.itemActions}>
            <Badge variant={statusDisplay.variant}>{statusDisplay.label}</Badge>
            <Link to="/customer/requests">
              <Button variant="secondary" size="sm">
                Back to Requests
              </Button>
            </Link>
          </div>
        }
      >
        <div className={styles.kvGrid}>
          <div>
            <p className={styles.kvLabel}>Started</p>
            <p className={styles.kvValue}>{formatIsoDate(workflow.started_at)}</p>
          </div>
          <div>
            <p className={styles.kvLabel}>Last Updated</p>
            <p className={styles.kvValue}>{formatIsoDate(workflow.updated_at)}</p>
          </div>
          {workflow.customer_request ? (
            <div style={{ gridColumn: "1 / -1" }}>
              <p className={styles.kvLabel}>Original Request</p>
              <p className={styles.kvValue}>{workflow.customer_request}</p>
            </div>
          ) : null}
          {workflow.escalation_reason ? (
            <div>
              <p className={styles.kvLabel}>Escalation Note</p>
              <p className={styles.kvValue}>{workflow.escalation_reason}</p>
            </div>
          ) : null}
          {workflow.verification_status ? (
            <div>
              <p className={styles.kvLabel}>Verification Status</p>
              <p className={styles.kvValue}>{workflow.verification_status}</p>
            </div>
          ) : null}
        </div>
      </Card>

      <Card title="Workflow Progress" subtitle="Current stage based on persisted workflow state.">
        <ol className={styles.timeline} aria-label="Workflow progress">
          {stages.map((step) => (
            <li
              key={step.key}
              className={[
                styles.timelineStep,
                step.state === "done" ? styles.timelineStepDone : "",
                step.state === "active" ? styles.timelineStepActive : "",
              ]
                .filter(Boolean)
                .join(" ")}
            >
              <span className={styles.timelineLabel}>
                {step.state === "done" ? (
                  <CheckCircle2
                    size={13}
                    aria-hidden="true"
                    style={{ marginRight: "0.25rem", verticalAlign: "middle" }}
                  />
                ) : (
                  <Clock
                    size={13}
                    aria-hidden="true"
                    style={{ marginRight: "0.25rem", verticalAlign: "middle" }}
                  />
                )}
                {step.label}
              </span>
              <span className={styles.timelineState}>
                {step.state === "done"
                  ? "Completed"
                  : step.state === "active"
                    ? "In Progress"
                    : "Pending"}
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
                        style={{ marginRight: "0.35rem", verticalAlign: "middle" }}
                      />
                      {item}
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
              <p style={{ margin: 0, fontSize: "var(--text-sm)", color: "var(--color-text)" }}>
                {workflow.investigation_summary}
              </p>
            ) : null}
            {verifiedFacts.length > 0 ? (
              <ul className={styles.list}>
                {verifiedFacts.map((fact, idx) => (
                  <li key={idx} className={styles.listItem}>
                    <span className={styles.itemMeta}>{fact}</span>
                  </li>
                ))}
              </ul>
            ) : null}
            {evidenceRefs.length > 0 ? (
              <p className={styles.itemMeta} style={{ margin: 0 }}>
                Verified checks:{" "}
                {evidenceRefs.map((ref) => `${ref.tool_name} (${ref.summary})`).join(", ")}
              </p>
            ) : null}
          </div>
        ) : (
          <p style={{ margin: 0, color: "var(--color-text-secondary)", fontSize: "var(--text-sm)" }}>
            Investigation findings are not available yet.
          </p>
        )}
      </Card>

      <Card
        title="Proposed Resolution"
        actions={<Badge variant={resolutionBadge.variant}>{resolutionBadge.label}</Badge>}
      >
        {proposal ? (
          <div className={styles.stack}>
            <div className={styles.kvGrid}>
              <div>
                <p className={styles.kvLabel}>Resolution Type</p>
                <p className={styles.kvValue}>{proposal.resolution_type}</p>
              </div>
              <div>
                <p className={styles.kvLabel}>Proposed Action</p>
                <p className={styles.kvValue}>{proposal.proposed_action}</p>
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
              <p className={styles.kvValue}>{proposal.explanation}</p>
            </div>
          </div>
        ) : (
          <p style={{ margin: 0, color: "var(--color-text-secondary)", fontSize: "var(--text-sm)" }}>
            No resolution proposal has been generated yet.
          </p>
        )}
      </Card>

      <Card title="Policy Evidence" subtitle="Policy citations referenced for this request.">
        {citations.length > 0 ? (
          <ul className={styles.list}>
            {citations.map((cit, idx) => (
              <li key={`${cit.policy_id}-${idx}`} className={styles.listItem}>
                <div className={styles.itemPrimary}>
                  <span className={styles.itemTitle}>
                    <FileText
                      size={14}
                      aria-hidden="true"
                      style={{ marginRight: "0.35rem", verticalAlign: "middle" }}
                    />
                    {cit.policy_title} ({cit.policy_id})
                  </span>
                  <span className={styles.itemMeta}>
                    {cit.section_title ? `Section: ${cit.section_title}` : "General"}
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
          <p style={{ margin: 0, color: "var(--color-text-secondary)", fontSize: "var(--text-sm)" }}>
            No policy citations attached to this workflow yet.
          </p>
        )}
      </Card>
    </div>
  );
}
