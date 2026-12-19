export type AccountRole = "customer" | "reviewer";

export interface AuthenticatedAccount {
  account_id: number;
  email: string;
  role: AccountRole;
  customer_id: number | null;
  reviewer_id: string | null;
  reviewer_role: string | null;
  is_active: boolean;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  expires_at: string;
  account: AuthenticatedAccount;
}

export type WorkflowStatus =
  | "running"
  | "completed"
  | "escalated"
  | "failed"
  | "interrupted"
  | "awaiting_approval"
  | "needs_information"
  | "rejected"
  | "pending_verification";

export type ApprovalStatus =
  | "pending"
  | "approved"
  | "rejected"
  | "expired"
  | "cancelled";

export interface CustomerProfile {
  customer_id: number;
  name: string;
  email: string;
  created_at: string;
}

export interface CustomerOrderItem {
  order_item_id: number;
  product_name: string;
  quantity: number;
  unit_price_minor: number;
}

export interface CustomerOrderSummary {
  order_id: number;
  status: string;
  currency: string;
  total_amount_minor: number;
  delivered_at: string | null;
  created_at: string;
  items?: CustomerOrderItem[];
}

export interface CustomerOrdersListResponse {
  orders: CustomerOrderSummary[];
  limit: number;
  offset: number;
}

export interface CustomerWorkflowSummary {
  thread_id: string;
  workflow_reference?: string | null;
  current_stage: string;
  workflow_status: WorkflowStatus;
  needs_information: boolean;
  started_at: string;
  updated_at: string;
}

export interface CustomerWorkflowListResponse {
  workflows: CustomerWorkflowSummary[];
  limit: number;
  offset: number;
}

export type PolicyCategory =
  | "return"
  | "refund"
  | "damaged_product"
  | "cancellation"
  | "warranty";

export interface RefundItemRequest {
  order_item_id: number;
  quantity: number;
}

export interface CustomerWorkflowCreateRequest {
  customer_request: string;
  order_id?: number;
  selected_refund_items?: RefundItemRequest[];
  requested_policy_categories?: PolicyCategory[];
}

export interface CustomerPolicyCitation {
  policy_id: string;
  policy_title: string;
  section_title: string | null;
  version: string | null;
  supporting_text?: string | null;
}

export interface CustomerEvidenceReference {
  tool_name: string;
  summary: string;
}

export interface CustomerProposedResolution {
  resolution_type: string;
  proposed_action: string;
  explanation: string;
  estimated_refund_minor: number | null;
  currency: string | null;
  missing_information: string[];
  supporting_citations: CustomerPolicyCitation[];
}

export interface CustomerWorkflowDetail {
  thread_id: string;
  workflow_reference?: string | null;
  customer_request?: string | null;
  current_stage: string;
  workflow_status: WorkflowStatus;
  resumed: boolean;
  needs_information: boolean;
  started_at: string;
  updated_at: string;
  investigation_summary?: string | null;
  verified_facts?: string[];
  evidence_references?: CustomerEvidenceReference[];
  supporting_citations?: CustomerPolicyCitation[];
  proposed_resolution: CustomerProposedResolution | null;
  verification_status: string | null;
  escalation_reason: string | null;
  /** Allowlisted final decision, e.g. "return_rejection_finalized". */
  final_outcome?: string | null;
  final_outcome_explanation?: string | null;
}

export interface CustomerWorkflowRespondRequest {
  response_text: string;
}

export interface ReviewerWorkflowQueueItem {
  thread_id: string;
  workflow_reference?: string | null;
  approval_id: string;
  customer_id: number;
  resolution_type: string;
  amount_minor: number | null;
  currency: string | null;
  risk_level: string;
  approval_status: ApprovalStatus;
  requester_id: string | null;
  reviewer_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface ReviewerWorkflowListResponse {
  workflows: ReviewerWorkflowQueueItem[];
  limit: number;
  offset: number;
}

export interface ReviewerApproveRequest {
  comments?: string;
}

export interface ReviewerRejectRequest {
  reason: string;
}

export interface ReviewerRiskSummary {
  risk_level: string;
  automatic_execution_allowed: boolean;
  human_approval_required: boolean;
  reason_codes: string[];
  risk_factors: string[];
  explanation: string;
}

export interface ReviewerExecutionSummary {
  executed: boolean;
  verification_status: string;
  action_type: string;
  amount_minor: number | null;
  currency: string | null;
  idempotent_replay: boolean;
  message: string;
}

export interface ReviewerWorkflowDetail {
  thread_id: string;
  workflow_reference?: string | null;
  customer_id: number;
  customer_name: string | null;
  customer_request: string | null;
  current_stage: string;
  workflow_status: WorkflowStatus;
  resumed: boolean;
  started_at: string;
  updated_at: string;
  investigation_summary: string | null;
  verified_facts: string[];
  policy_citations: CustomerPolicyCitation[];
  proposed_resolution: CustomerProposedResolution | null;
  risk_assessment: ReviewerRiskSummary | null;
  approval_id: string | null;
  approval_status: ApprovalStatus | null;
  execution_status: ReviewerExecutionSummary | null;
  verification_status: string | null;
  escalation_reason: string | null;
}

export interface ReviewerAuditEvent {
  event_id: string;
  event_type: string;
  actor_type: string;
  actor_id: string | null;
  created_at: string;
  metadata: Record<string, unknown>;
}

export interface ReviewerAuditListResponse {
  thread_id: string;
  workflow_reference?: string | null;
  events: ReviewerAuditEvent[];
}

export type EscalationStatus =
  | "open"
  | "acknowledged"
  | "resolved"
  | "dismissed";

export interface ReviewerEscalationItem {
  escalation_id: string;
  thread_id: string;
  workflow_reference?: string | null;
  customer_id: number;
  escalation_category: string;
  escalation_reason: string;
  source_stage: string;
  status: EscalationStatus;
  assigned_reviewer_id: string | null;
  created_at: string;
  updated_at: string;
  acknowledged_at: string | null;
  resolved_at: string | null;
}

export interface ReviewerEscalationListResponse {
  escalations: ReviewerEscalationItem[];
  limit: number;
  offset: number;
}

export interface ReviewerEscalationDetailResponse extends ReviewerEscalationItem {
  policy_references: string[];
  resolution_notes: string | null;
  audit_events: ReviewerAuditEvent[];
}

export interface ReviewerEscalationResolveRequest {
  resolution_notes: string;
}

export interface ReviewerEscalationDismissRequest {
  reason: string;
}
