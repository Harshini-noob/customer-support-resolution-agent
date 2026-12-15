import { apiClient } from "@/lib/apiClient";
import type {
  ApprovalStatus,
  EscalationStatus,
  ReviewerApproveRequest,
  ReviewerAuditListResponse,
  ReviewerEscalationDetailResponse,
  ReviewerEscalationDismissRequest,
  ReviewerEscalationListResponse,
  ReviewerEscalationResolveRequest,
  ReviewerRejectRequest,
  ReviewerWorkflowDetail,
  ReviewerWorkflowListResponse,
} from "@/types/api";

export interface ReviewerQueueParams {
  status?: ApprovalStatus | "";
  risk_level?: string;
  limit?: number;
  offset?: number;
}

export interface ReviewerEscalationParams {
  status?: EscalationStatus | "";
  category?: string;
  limit?: number;
  offset?: number;
}

function buildQueueQuery(params: ReviewerQueueParams = {}): string {
  const search = new URLSearchParams({
    limit: String(params.limit ?? 20),
    offset: String(params.offset ?? 0),
  });
  if (params.status) {
    search.set("status", params.status);
  }
  if (params.risk_level && params.risk_level.trim()) {
    search.set("risk_level", params.risk_level.trim().toLowerCase());
  }
  return search.toString();
}

function buildEscalationQuery(params: ReviewerEscalationParams = {}): string {
  const search = new URLSearchParams({
    limit: String(params.limit ?? 20),
    offset: String(params.offset ?? 0),
  });
  if (params.status) {
    search.set("status", params.status);
  }
  if (params.category && params.category.trim()) {
    search.set("category", params.category.trim().toLowerCase());
  }
  return search.toString();
}

export const reviewerApi = {
  listWorkflows(params?: ReviewerQueueParams): Promise<ReviewerWorkflowListResponse> {
    return apiClient.get<ReviewerWorkflowListResponse>(
      `/api/v1/reviewer/workflows?${buildQueueQuery(params)}`,
    );
  },

  getWorkflow(threadId: string): Promise<ReviewerWorkflowDetail> {
    return apiClient.get<ReviewerWorkflowDetail>(
      `/api/v1/reviewer/workflows/${encodeURIComponent(threadId)}`,
    );
  },

  approveWorkflow(
    threadId: string,
    payload: ReviewerApproveRequest,
  ): Promise<ReviewerWorkflowDetail> {
    return apiClient.post<ReviewerWorkflowDetail>(
      `/api/v1/reviewer/workflows/${encodeURIComponent(threadId)}/approve`,
      payload,
    );
  },

  rejectWorkflow(
    threadId: string,
    payload: ReviewerRejectRequest,
  ): Promise<ReviewerWorkflowDetail> {
    return apiClient.post<ReviewerWorkflowDetail>(
      `/api/v1/reviewer/workflows/${encodeURIComponent(threadId)}/reject`,
      payload,
    );
  },

  getWorkflowAudit(threadId: string): Promise<ReviewerAuditListResponse> {
    return apiClient.get<ReviewerAuditListResponse>(
      `/api/v1/reviewer/workflows/${encodeURIComponent(threadId)}/audit`,
    );
  },

  listEscalations(
    params?: ReviewerEscalationParams,
  ): Promise<ReviewerEscalationListResponse> {
    return apiClient.get<ReviewerEscalationListResponse>(
      `/api/v1/reviewer/escalations?${buildEscalationQuery(params)}`,
    );
  },

  getEscalation(
    escalationId: string,
  ): Promise<ReviewerEscalationDetailResponse> {
    return apiClient.get<ReviewerEscalationDetailResponse>(
      `/api/v1/reviewer/escalations/${encodeURIComponent(escalationId)}`,
    );
  },

  acknowledgeEscalation(
    escalationId: string,
  ): Promise<ReviewerEscalationDetailResponse> {
    return apiClient.post<ReviewerEscalationDetailResponse>(
      `/api/v1/reviewer/escalations/${encodeURIComponent(escalationId)}/acknowledge`,
    );
  },

  resolveEscalation(
    escalationId: string,
    payload: ReviewerEscalationResolveRequest,
  ): Promise<ReviewerEscalationDetailResponse> {
    return apiClient.post<ReviewerEscalationDetailResponse>(
      `/api/v1/reviewer/escalations/${encodeURIComponent(escalationId)}/resolve`,
      payload,
    );
  },

  dismissEscalation(
    escalationId: string,
    payload: ReviewerEscalationDismissRequest,
  ): Promise<ReviewerEscalationDetailResponse> {
    return apiClient.post<ReviewerEscalationDetailResponse>(
      `/api/v1/reviewer/escalations/${encodeURIComponent(escalationId)}/dismiss`,
      payload,
    );
  },
};
