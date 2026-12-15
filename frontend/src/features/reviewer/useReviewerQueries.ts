import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useAuth } from "@/features/auth/AuthContext";
import {
  reviewerApi,
  type ReviewerEscalationParams,
  type ReviewerQueueParams,
} from "@/features/reviewer/reviewerApi";
import type {
  ReviewerApproveRequest,
  ReviewerEscalationDismissRequest,
  ReviewerEscalationResolveRequest,
  ReviewerRejectRequest,
} from "@/types/api";

export const reviewerQueryKeys = {
  workflows: (
    reviewerId: string | null | undefined,
    params: {
      status: string;
      risk_level: string;
      limit: number;
      offset: number;
    },
  ) => ["reviewer", reviewerId ?? "anonymous", "workflows", params] as const,
  workflowDetail: (
    reviewerId: string | null | undefined,
    threadId: string | undefined,
  ) => ["reviewer", reviewerId ?? "anonymous", "workflows", "detail", threadId ?? ""] as const,
  workflowAudit: (
    reviewerId: string | null | undefined,
    threadId: string | undefined,
  ) => ["reviewer", reviewerId ?? "anonymous", "workflows", "audit", threadId ?? ""] as const,
  escalations: (
    reviewerId: string | null | undefined,
    params: {
      status: string;
      category: string;
      limit: number;
      offset: number;
    },
  ) => ["reviewer", reviewerId ?? "anonymous", "escalations", params] as const,
  escalationDetail: (
    reviewerId: string | null | undefined,
    escalationId: string | undefined,
  ) => ["reviewer", reviewerId ?? "anonymous", "escalations", "detail", escalationId ?? ""] as const,
};

export function useReviewerWorkflows(params: ReviewerQueueParams = {}) {
  const { account, isAuthenticated } = useAuth();
  const reviewerId = account?.reviewer_id;

  const resolved = {
    status: params.status ?? "",
    risk_level: params.risk_level ?? "",
    limit: params.limit ?? 20,
    offset: params.offset ?? 0,
  };

  return useQuery({
    queryKey: reviewerQueryKeys.workflows(reviewerId, resolved),
    queryFn: () => reviewerApi.listWorkflows(resolved),
    enabled:
      isAuthenticated &&
      account?.role === "reviewer" &&
      Boolean(reviewerId),
  });
}

export function useReviewerWorkflowDetail(threadId: string | undefined) {
  const { account, isAuthenticated } = useAuth();
  const reviewerId = account?.reviewer_id;

  return useQuery({
    queryKey: reviewerQueryKeys.workflowDetail(reviewerId, threadId),
    queryFn: () => reviewerApi.getWorkflow(threadId ?? ""),
    enabled:
      isAuthenticated &&
      account?.role === "reviewer" &&
      Boolean(reviewerId) &&
      Boolean(threadId && threadId.trim()),
  });
}

export function useApproveReviewerWorkflow(threadId: string | undefined) {
  const { account } = useAuth();
  const queryClient = useQueryClient();
  const reviewerId = account?.reviewer_id;

  return useMutation({
    mutationFn: (payload: ReviewerApproveRequest) =>
      reviewerApi.approveWorkflow(threadId ?? "", payload),
    onSuccess: () => {
      if (reviewerId) {
        void queryClient.invalidateQueries({
          queryKey: ["reviewer", reviewerId, "workflows"],
        });
      }
    },
  });
}

export function useRejectReviewerWorkflow(threadId: string | undefined) {
  const { account } = useAuth();
  const queryClient = useQueryClient();
  const reviewerId = account?.reviewer_id;

  return useMutation({
    mutationFn: (payload: ReviewerRejectRequest) =>
      reviewerApi.rejectWorkflow(threadId ?? "", payload),
    onSuccess: () => {
      if (reviewerId) {
        void queryClient.invalidateQueries({
          queryKey: ["reviewer", reviewerId, "workflows"],
        });
      }
    },
  });
}

export function useReviewerWorkflowAudit(threadId: string | undefined) {
  const { account, isAuthenticated } = useAuth();
  const reviewerId = account?.reviewer_id;

  return useQuery({
    queryKey: reviewerQueryKeys.workflowAudit(reviewerId, threadId),
    queryFn: () => reviewerApi.getWorkflowAudit(threadId ?? ""),
    refetchOnMount: "always",
    staleTime: 0,
    enabled:
      isAuthenticated &&
      account?.role === "reviewer" &&
      Boolean(reviewerId) &&
      Boolean(threadId && threadId.trim()),
  });
}

export function useReviewerEscalations(params: ReviewerEscalationParams = {}) {
  const { account, isAuthenticated } = useAuth();
  const reviewerId = account?.reviewer_id;

  const resolved = {
    status: params.status ?? "",
    category: params.category ?? "",
    limit: params.limit ?? 20,
    offset: params.offset ?? 0,
  };

  return useQuery({
    queryKey: reviewerQueryKeys.escalations(reviewerId, resolved),
    queryFn: () => reviewerApi.listEscalations(resolved),
    enabled:
      isAuthenticated &&
      account?.role === "reviewer" &&
      Boolean(reviewerId),
  });
}

export function useReviewerEscalationDetail(
  escalationId: string | undefined,
) {
  const { account, isAuthenticated } = useAuth();
  const reviewerId = account?.reviewer_id;

  return useQuery({
    queryKey: reviewerQueryKeys.escalationDetail(reviewerId, escalationId),
    queryFn: () => reviewerApi.getEscalation(escalationId ?? ""),
    enabled:
      isAuthenticated &&
      account?.role === "reviewer" &&
      Boolean(reviewerId) &&
      Boolean(escalationId && escalationId.trim()),
  });
}

export function useAcknowledgeEscalation(escalationId: string | undefined) {
  const { account } = useAuth();
  const queryClient = useQueryClient();
  const reviewerId = account?.reviewer_id;

  return useMutation({
    mutationFn: () => reviewerApi.acknowledgeEscalation(escalationId ?? ""),
    onSuccess: () => {
      if (reviewerId) {
        void queryClient.invalidateQueries({
          queryKey: ["reviewer", reviewerId, "escalations"],
        });
      }
    },
  });
}

export function useResolveEscalation(escalationId: string | undefined) {
  const { account } = useAuth();
  const queryClient = useQueryClient();
  const reviewerId = account?.reviewer_id;

  return useMutation({
    mutationFn: (payload: ReviewerEscalationResolveRequest) =>
      reviewerApi.resolveEscalation(escalationId ?? "", payload),
    onSuccess: () => {
      if (reviewerId) {
        void queryClient.invalidateQueries({
          queryKey: ["reviewer", reviewerId, "escalations"],
        });
      }
    },
  });
}

export function useDismissEscalation(escalationId: string | undefined) {
  const { account } = useAuth();
  const queryClient = useQueryClient();
  const reviewerId = account?.reviewer_id;

  return useMutation({
    mutationFn: (payload: ReviewerEscalationDismissRequest) =>
      reviewerApi.dismissEscalation(escalationId ?? "", payload),
    onSuccess: () => {
      if (reviewerId) {
        void queryClient.invalidateQueries({
          queryKey: ["reviewer", reviewerId, "escalations"],
        });
      }
    },
  });
}
