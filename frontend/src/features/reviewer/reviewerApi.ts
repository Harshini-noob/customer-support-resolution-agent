import { apiClient } from "@/lib/apiClient";
import type {
  ApprovalStatus,
  ReviewerApproveRequest,
  ReviewerAuditListResponse,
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
};
