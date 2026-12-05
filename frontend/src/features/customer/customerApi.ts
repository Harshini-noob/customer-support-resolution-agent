import { apiClient } from "@/lib/apiClient";
import type {
  CustomerOrdersListResponse,
  CustomerProfile,
  CustomerWorkflowCreateRequest,
  CustomerWorkflowDetail,
  CustomerWorkflowListResponse,
  CustomerWorkflowRespondRequest,
} from "@/types/api";

export interface PaginationParams {
  limit?: number;
  offset?: number;
}

function buildPaginationQuery({ limit = 20, offset = 0 }: PaginationParams = {}): string {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  return params.toString();
}

export const customerApi = {
  getProfile(): Promise<CustomerProfile> {
    return apiClient.get<CustomerProfile>("/api/v1/customer/profile");
  },

  listOrders(params?: PaginationParams): Promise<CustomerOrdersListResponse> {
    return apiClient.get<CustomerOrdersListResponse>(
      `/api/v1/customer/orders?${buildPaginationQuery(params)}`,
    );
  },

  listWorkflows(params?: PaginationParams): Promise<CustomerWorkflowListResponse> {
    return apiClient.get<CustomerWorkflowListResponse>(
      `/api/v1/customer/workflows?${buildPaginationQuery(params)}`,
    );
  },

  createWorkflow(
    payload: CustomerWorkflowCreateRequest,
  ): Promise<CustomerWorkflowDetail> {
    return apiClient.post<CustomerWorkflowDetail>(
      "/api/v1/customer/workflows",
      payload,
    );
  },

  getWorkflow(threadId: string): Promise<CustomerWorkflowDetail> {
    return apiClient.get<CustomerWorkflowDetail>(
      `/api/v1/customer/workflows/${encodeURIComponent(threadId)}`,
    );
  },

  respondToWorkflow(
    threadId: string,
    payload: CustomerWorkflowRespondRequest,
  ): Promise<CustomerWorkflowDetail> {
    return apiClient.post<CustomerWorkflowDetail>(
      `/api/v1/customer/workflows/${encodeURIComponent(threadId)}/respond`,
      payload,
    );
  },
};
