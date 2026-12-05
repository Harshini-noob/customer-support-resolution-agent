import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useAuth } from "@/features/auth/AuthContext";
import { customerApi, type PaginationParams } from "@/features/customer/customerApi";
import type {
  CustomerWorkflowCreateRequest,
  CustomerWorkflowRespondRequest,
} from "@/types/api";

export const customerQueryKeys = {
  profile: (customerId: number | null | undefined) =>
    ["customer", customerId ?? "anonymous", "profile"] as const,
  orders: (
    customerId: number | null | undefined,
    params: Required<PaginationParams>,
  ) => ["customer", customerId ?? "anonymous", "orders", params] as const,
  workflows: (
    customerId: number | null | undefined,
    params: Required<PaginationParams>,
  ) => ["customer", customerId ?? "anonymous", "workflows", params] as const,
  workflowDetail: (
    customerId: number | null | undefined,
    threadId: string | undefined,
  ) => ["customer", customerId ?? "anonymous", "workflows", "detail", threadId ?? ""] as const,
};

export function useCustomerProfile() {
  const { account, isAuthenticated } = useAuth();
  const customerId = account?.customer_id;

  return useQuery({
    queryKey: customerQueryKeys.profile(customerId),
    queryFn: () => customerApi.getProfile(),
    enabled: isAuthenticated && account?.role === "customer" && customerId != null,
  });
}

export function useCustomerOrders(params: PaginationParams = {}) {
  const { account, isAuthenticated } = useAuth();
  const customerId = account?.customer_id;
  const resolved = {
    limit: params.limit ?? 20,
    offset: params.offset ?? 0,
  };

  return useQuery({
    queryKey: customerQueryKeys.orders(customerId, resolved),
    queryFn: () => customerApi.listOrders(resolved),
    enabled: isAuthenticated && account?.role === "customer" && customerId != null,
  });
}

export function useCustomerWorkflows(params: PaginationParams = {}) {
  const { account, isAuthenticated } = useAuth();
  const customerId = account?.customer_id;
  const resolved = {
    limit: params.limit ?? 20,
    offset: params.offset ?? 0,
  };

  return useQuery({
    queryKey: customerQueryKeys.workflows(customerId, resolved),
    queryFn: () => customerApi.listWorkflows(resolved),
    enabled: isAuthenticated && account?.role === "customer" && customerId != null,
  });
}

export function useCreateCustomerWorkflow() {
  const { account } = useAuth();
  const queryClient = useQueryClient();
  const customerId = account?.customer_id;

  return useMutation({
    mutationFn: (payload: CustomerWorkflowCreateRequest) =>
      customerApi.createWorkflow(payload),
    onSuccess: () => {
      if (customerId != null) {
        void queryClient.invalidateQueries({
          queryKey: ["customer", customerId, "workflows"],
        });
      }
    },
  });
}

export function useCustomerWorkflowDetail(threadId: string | undefined) {
  const { account, isAuthenticated } = useAuth();
  const customerId = account?.customer_id;

  return useQuery({
    queryKey: customerQueryKeys.workflowDetail(customerId, threadId),
    queryFn: () => customerApi.getWorkflow(threadId ?? ""),
    enabled:
      isAuthenticated &&
      account?.role === "customer" &&
      customerId != null &&
      Boolean(threadId && threadId.trim()),
  });
}

export function useRespondToCustomerWorkflow(threadId: string | undefined) {
  const { account } = useAuth();
  const queryClient = useQueryClient();
  const customerId = account?.customer_id;

  return useMutation({
    mutationFn: (payload: CustomerWorkflowRespondRequest) =>
      customerApi.respondToWorkflow(threadId ?? "", payload),
    onSuccess: () => {
      if (customerId != null) {
        void queryClient.invalidateQueries({
          queryKey: ["customer", customerId, "workflows"],
        });
      }
    },
  });
}
