import type { BadgeVariant } from "@/components";
import type { CustomerWorkflowSummary, WorkflowStatus } from "@/types/api";

export interface WorkflowStatusDisplay {
  label: string;
  variant: BadgeVariant;
}

export function getWorkflowStatusDisplay(status: WorkflowStatus): WorkflowStatusDisplay {
  switch (status) {
    case "completed":
      return { label: "Resolved", variant: "success" };
    case "needs_information":
      return { label: "Awaiting Your Response", variant: "warning" };
    case "awaiting_approval":
      return { label: "Under Review", variant: "info" };
    case "pending_verification":
      return { label: "Pending Verification", variant: "info" };
    case "running":
    case "interrupted":
      return { label: "In Progress", variant: "info" };
    case "escalated":
      return { label: "Escalated", variant: "warning" };
    case "rejected":
      return { label: "Rejected", variant: "danger" };
    case "failed":
      return { label: "Failed", variant: "danger" };
  }
}

export function formatWorkflowReference(
  workflowReference: string | null | undefined,
  _threadId?: string | null | undefined,
  _fallbackPrefix = "Request #",
  _sliceLength?: number,
): string {
  const ref = workflowReference?.trim();
  if (ref) {
    return ref;
  }
  return "Workflow Reference Unavailable";
}

export function getCustomerStageLabel(stage: string): string {
  switch (stage.toLowerCase()) {
    case "investigation":
    case "investigate":
      return "Investigation";
    case "policy":
      return "Policy Assessment";
    case "resolution":
    case "propose":
      return "Resolution Proposal";
    case "risk_assessment":
      return "Risk Assessment";
    case "awaiting_approval":
      return "Human Review";
    case "execution":
    case "execute":
      return "Execution";
    case "verification":
    case "verify":
      return "Outcome Verification";
    case "completed":
      return "Completed";
    case "escalated":
    case "escalation":
      return "Escalated";
    case "rejected":
      return "Rejected";
    case "failed":
      return "Failed";
    default:
      return humanizeIdentifier(stage);
  }
}

function humanizeIdentifier(value: string): string {
  return value
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function getOrderStatusVariant(status: string): BadgeVariant {
  switch (status.toLowerCase()) {
    case "delivered":
    case "paid":
      return "success";
    case "processing":
    case "shipped":
      return "info";
    case "pending":
      return "warning";
    case "cancelled":
    case "refunded":
      return "neutral";
    default:
      return "neutral";
  }
}

export function formatMinorCurrency(amountMinor: number, currency: string): string {
  try {
    return new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: currency.toUpperCase(),
    }).format(amountMinor / 100);
  } catch {
    return `${(amountMinor / 100).toFixed(2)} ${currency}`;
  }
}

export function formatIsoDate(isoString: string): string {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) {
    return isoString;
  }
  return new Intl.DateTimeFormat("en-US", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

export interface WorkflowSummaryCounts {
  total: number;
  inProgress: number;
  awaitingResponse: number;
  resolved: number;
}

export function computeWorkflowCounts(
  workflows: CustomerWorkflowSummary[],
): WorkflowSummaryCounts {
  let inProgress = 0;
  let awaitingResponse = 0;
  let resolved = 0;

  for (const wf of workflows) {
    if (wf.workflow_status === "needs_information" || wf.needs_information) {
      awaitingResponse += 1;
    } else if (wf.workflow_status === "completed") {
      resolved += 1;
    } else if (
      wf.workflow_status === "running" ||
      wf.workflow_status === "interrupted" ||
      wf.workflow_status === "awaiting_approval" ||
      wf.workflow_status === "pending_verification" ||
      wf.workflow_status === "escalated"
    ) {
      inProgress += 1;
    }
  }

  return {
    total: workflows.length,
    inProgress,
    awaitingResponse,
    resolved,
  };
}

export function formatResolutionType(resolutionType: string): string {
  switch (resolutionType.toLowerCase()) {
    case "refund":
      return "Refund";
    case "replacement":
      return "Replacement";
    case "cancellation":
      return "Cancellation";
    case "return_rejection":
      return "Return / Refund Rejection";
    case "escalation":
      return "Specialist Escalation";
    case "request_information":
      return "More Information Requested";
    case "no_action":
      return "No Action Required";
    default:
      return resolutionType
        .replace(/_/g, " ")
        .replace(/\b\w/g, (ch) => ch.toUpperCase());
  }
}

export function formatCustomerInvestigationSummary(summary: string): string {
  if (/^completed via deterministic fast path/i.test(summary.trim())) {
    return "Order and account records were checked automatically.";
  }
  return summary;
}

export function formatEvidenceCheckLabel(toolName: string): string {
  switch (toolName) {
    case "investigate_customer":
      return "Order & account verification";
    case "get_order_details":
      return "Order details check";
    case "get_payment_verification":
      return "Payment verification";
    case "get_return_history":
      return "Return history check";
    case "get_customer_tickets":
      return "Support ticket history check";
    default:
      return toolName
        .replace(/_/g, " ")
        .replace(/\b\w/g, (ch) => ch.toUpperCase());
  }
}

const SNAKE_CASE_TOKEN_RE = /(['"`]?)\b([a-z]+(?:_[a-z]+)+)\b\1/g;

/**
 * Normalize backend free text for customer display: strips lightweight markdown
 * syntax (headings, bullets, bold/italic, inline code) and replaces raw
 * snake_case enum identifiers (e.g. 'return_rejection') with readable labels.
 */
export function formatCustomerText(text: string): string {
  return text
    .split(/\r?\n/)
    .map((line) =>
      line
        .replace(/^\s{0,3}#{1,6}\s+/, "")
        .replace(/^\s*[-*+]\s+/, "")
        .replace(/\*\*([^*]+)\*\*/g, "$1")
        .replace(/__([^_]+)__/g, "$1")
        .replace(/`([^`]+)`/g, "$1"),
    )
    .join("\n")
    .replace(SNAKE_CASE_TOKEN_RE, (_match, _quote: string, token: string) =>
      formatResolutionType(token),
    )
    .trim();
}
