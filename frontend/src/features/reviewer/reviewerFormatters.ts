import type { BadgeVariant } from "@/components";
import type {
  ApprovalStatus,
  EscalationStatus,
  ReviewerWorkflowQueueItem,
} from "@/types/api";

export function getRiskLevelVariant(riskLevel: string): BadgeVariant {
  switch (riskLevel.toLowerCase()) {
    case "high":
      return "danger";
    case "medium":
      return "warning";
    case "low":
      return "success";
    default:
      return "neutral";
  }
}

export function getApprovalStatusVariant(status: ApprovalStatus): BadgeVariant {
  switch (status) {
    case "pending":
      return "warning";
    case "approved":
      return "success";
    case "rejected":
      return "danger";
    case "expired":
    case "cancelled":
      return "neutral";
  }
}

export function getEscalationStatusVariant(
  status: EscalationStatus,
): BadgeVariant {
  switch (status) {
    case "open":
      return "warning";
    case "acknowledged":
      return "info";
    case "resolved":
      return "success";
    case "dismissed":
      return "neutral";
  }
}

/** Human-readable label for a snake_case status value (e.g. "in_review" -> "In Review"). */
export function formatStatusLabel(status: string): string {
  return formatEscalationCategory(status);
}

export function formatEscalationCategory(category: string): string {
  return category
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export function formatCompactId(
  value: string | null | undefined,
  maxLength = 14,
): string {
  const cleaned = value?.trim() ?? "";
  if (!cleaned) return "—";
  if (cleaned.length <= maxLength) return cleaned;
  return `${cleaned.slice(0, Math.max(4, maxLength - 2))}…`;
}

export interface ReviewerWorkflowIdentifierDisplay {
  primary: string;
  secondary: string | null;
  isFriendly: boolean;
  internalId: string;
}

export function getReviewerWorkflowIdentifier(
  workflowReference: string | null | undefined,
  threadId: string,
): ReviewerWorkflowIdentifierDisplay {
  const ref = workflowReference?.trim();
  const tid = threadId.trim();
  if (ref) {
    return {
      primary: ref,
      secondary: tid && tid !== ref ? formatCompactId(tid, 10) : null,
      isFriendly: true,
      internalId: tid,
    };
  }
  return {
    primary: "Workflow Reference Unavailable",
    secondary: tid ? formatCompactId(tid, 14) : null,
    isFriendly: false,
    internalId: tid,
  };
}

export function getWorkflowRouteId(
  workflowReference: string | null | undefined,
  threadId: string,
): string {
  const ref = workflowReference?.trim();
  return ref || threadId;
}

export interface ReviewerSampleMetrics {
  sampleCount: number;
  pendingCount: number;
  highRiskCount: number;
  mediumRiskCount: number;
  otherStatusCount: number;
}

export function computeSampleMetrics(
  items: ReviewerWorkflowQueueItem[],
): ReviewerSampleMetrics {
  let pendingCount = 0;
  let highRiskCount = 0;
  let mediumRiskCount = 0;
  let otherStatusCount = 0;

  for (const item of items) {
    if (item.approval_status === "pending") {
      pendingCount += 1;
    } else {
      otherStatusCount += 1;
    }

    const risk = item.risk_level.toLowerCase();
    if (risk === "high") {
      highRiskCount += 1;
    } else if (risk === "medium") {
      mediumRiskCount += 1;
    }
  }

  return {
    sampleCount: items.length,
    pendingCount,
    highRiskCount,
    mediumRiskCount,
    otherStatusCount,
  };
}
