from __future__ import annotations

import hashlib
import hmac
import logging
from typing import TYPE_CHECKING

from app.db.models.enums import ResolutionType

if TYPE_CHECKING:
    from app.agents.resolution_agent_schemas import ResolutionProposal
from app.integrations.exceptions import (
    ExecutionOutcome,
    IdempotencyConflictError,
    IntegrationTimeoutError,
    ProviderUnavailableError,
)
from app.integrations.execution_authorization import ExecutionAuthorization
from app.integrations.gateway import (
    PaymentIntegrationGateway,
    ShippingIntegrationGateway,
    create_integration_authorization,
)
from app.integrations.schemas import (
    PickupAddress,
    RefundExecutionRequest,
    ReturnPickupRequest,
)
from app.observability import get_metrics, mark_span_error, start_span
from app.schemas.refund import RefundItemRequest
from app.schemas.risk_approval import (
    RefundAllocationExecutionItem,
    SafeExecutionResult,
    VerificationOutcomeStatus,
)
from app.services.audit_service import AuditService
from app.services.exceptions import BusinessRuleViolationError, OwnershipError, ServiceError
from app.services.human_approval_service import compute_proposal_fingerprint
from app.services.refund_calculation_service import RefundCalculationService

logger = logging.getLogger(__name__)


class SafeExecutionService:
    """Executes only server-authorized, revalidated actions via T5 gateways."""

    def __init__(
        self,
        *,
        payment_gateway: PaymentIntegrationGateway | None = None,
        shipping_gateway: ShippingIntegrationGateway | None = None,
        refund_service: RefundCalculationService | None = None,
        audit_service: AuditService | None = None,
    ) -> None:
        self._payment_gateway = payment_gateway
        self._shipping_gateway = shipping_gateway
        self._refund_service = refund_service
        self._audit = audit_service

    @staticmethod
    def _derive_idempotency_key(
        workflow_id: str, action_type: ResolutionType, proposal_fingerprint: str
    ) -> str:
        return f"wf:{workflow_id}:{action_type.value}:{proposal_fingerprint[:16]}"

    @staticmethod
    def _hash_key(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

    def _record_audit(
        self,
        *,
        workflow_id: str,
        customer_id: int,
        event_type: str,
        proposal_fingerprint: str,
        metadata: dict,
        ignore_failure: bool = False,
    ) -> None:
        if self._audit is not None:
            try:
                with self._audit.transaction():
                    self._audit.record_event(
                        workflow_id=workflow_id,
                        customer_id=customer_id,
                        event_type=event_type,
                        actor_type="system",
                        proposal_fingerprint=proposal_fingerprint,
                        metadata=metadata,
                    )
            except ServiceError as exc:
                if not ignore_failure:
                    raise
                logger.error(
                    "Post-gateway audit persistence failed for %s (%s).",
                    event_type,
                    exc.error_code,
                )

    def execute_refund(
        self,
        *,
        authorization: ExecutionAuthorization,
        customer_id: int,
        workflow_id: str,
        order_id: int,
        proposal: ResolutionProposal,
        selected_items: list[RefundItemRequest],
    ) -> SafeExecutionResult:
        """Revalidate authorization, proposal, and RefundCalculationService, then execute."""
        if not isinstance(authorization, ExecutionAuthorization) or not authorization.is_valid():
            raise BusinessRuleViolationError("Valid ExecutionAuthorization is required.")
        if authorization.customer_id != customer_id:
            raise OwnershipError("ExecutionAuthorization", workflow_id)
        if authorization.workflow_id != workflow_id:
            raise BusinessRuleViolationError("Authorization workflow_id mismatch.")
        if authorization.action_type != ResolutionType.REFUND or proposal.resolution_type != ResolutionType.REFUND:
            raise BusinessRuleViolationError("Authorization is not valid for REFUND.")

        expected_fp = compute_proposal_fingerprint(
            proposal, customer_id=customer_id, workflow_id=workflow_id
        )
        if not hmac.compare_digest(authorization.proposal_fingerprint, expected_fp):
            raise BusinessRuleViolationError("Proposal fingerprint mismatch.")

        if self._payment_gateway is None or self._refund_service is None:
            raise BusinessRuleViolationError(
                "Payment gateway and RefundCalculationService are required."
            )

        # Revalidate eligibility, balance, and authoritative minor-unit amount immediately before execution
        recalc = self._refund_service.propose_refund(
            customer_id, order_id, selected_items
        )
        if (
            recalc.proposed_refund_minor != authorization.amount_minor
            or recalc.currency != authorization.currency
            or recalc.proposed_refund_minor != proposal.estimated_refund_minor
            or recalc.currency != proposal.currency
        ):
            raise BusinessRuleViolationError(
                "Recalculated refund amount or currency does not match authorized proposal."
            )

        if not recalc.payment_allocation:
            raise BusinessRuleViolationError("No payment allocation available for refund.")

        allocated_total = sum(a.allocated_refund_minor for a in recalc.payment_allocation)
        if allocated_total != recalc.proposed_refund_minor:
            raise BusinessRuleViolationError(
                "FIFO payment allocations do not sum to the proposed refund amount."
            )

        # Consume one-time authorization before calling external gateway
        authorization.consume()

        base_idem_key = self._derive_idempotency_key(
            workflow_id, ResolutionType.REFUND, expected_fp
        )
        gw_auth = create_integration_authorization(
            authorized_by="safe_execution_service",
            authorization_reference=authorization.approval_id or f"auto:{workflow_id}",
            authorized=True,
        )

        is_split = len(recalc.payment_allocation) > 1
        allocation_results: list[RefundAllocationExecutionItem] = []

        for alloc in recalc.payment_allocation:
            leg_idem_key = (
                f"{base_idem_key}:p{alloc.payment_id}" if is_split else base_idem_key
            )
            self._record_audit(
                workflow_id=workflow_id,
                customer_id=customer_id,
                event_type="execution_attempted",
                proposal_fingerprint=expected_fp,
                metadata={
                    "action_type": ResolutionType.REFUND.value,
                    "payment_id": alloc.payment_id,
                    "amount_minor": alloc.allocated_refund_minor,
                    "currency": alloc.currency,
                    "idempotency_key_hash": self._hash_key(leg_idem_key),
                    "approval_id": authorization.approval_id,
                    "split_leg": is_split,
                },
            )

            with start_span(
                "payment.execute",
                attributes={
                    "execution.action_type": ResolutionType.REFUND.value,
                    "execution.amount_minor": alloc.allocated_refund_minor,
                    "execution.currency": alloc.currency,
                    "execution.payment_id": alloc.payment_id,
                },
            ) as pay_span:
                try:
                    res = self._payment_gateway.execute_authorized_refund(
                        gw_auth,
                        RefundExecutionRequest(
                            payment_reference=alloc.provider_reference,
                            amount_minor=alloc.allocated_refund_minor,
                            currency=alloc.currency,
                            idempotency_key=leg_idem_key,
                        ),
                    )
                except (IntegrationTimeoutError, ProviderUnavailableError) as exc:
                    get_metrics().record_payment_execution("unknown")
                    mark_span_error(
                        pay_span,
                        code=exc.error_code,
                        message="Provider timed out or unavailable; outcome is unknown.",
                        error_type=exc.__class__.__name__,
                    )
                    self._record_audit(
                        workflow_id=workflow_id,
                        customer_id=customer_id,
                        event_type="execution_uncertain",
                        proposal_fingerprint=expected_fp,
                        metadata={
                            "error_code": exc.error_code,
                            "payment_id": alloc.payment_id,
                        },
                        ignore_failure=True,
                    )
                    allocation_results.append(
                        RefundAllocationExecutionItem(
                            payment_id=alloc.payment_id,
                            provider_reference=None,
                            idempotency_key=leg_idem_key,
                            amount_minor=alloc.allocated_refund_minor,
                            currency=alloc.currency,
                            verification_status=VerificationOutcomeStatus.UNKNOWN,
                            executed=False,
                            message="Provider timed out or unavailable; outcome is unknown and requires verification.",
                        )
                    )
                    break
                except IdempotencyConflictError as exc:
                    get_metrics().record_payment_execution("conflict")
                    mark_span_error(
                        pay_span,
                        code=exc.error_code,
                        message=exc.message,
                        error_type=exc.__class__.__name__,
                    )
                    self._record_audit(
                        workflow_id=workflow_id,
                        customer_id=customer_id,
                        event_type="execution_conflict",
                        proposal_fingerprint=expected_fp,
                        metadata={
                            "error_code": exc.error_code,
                            "payment_id": alloc.payment_id,
                        },
                        ignore_failure=True,
                    )
                    allocation_results.append(
                        RefundAllocationExecutionItem(
                            payment_id=alloc.payment_id,
                            provider_reference=None,
                            idempotency_key=leg_idem_key,
                            amount_minor=alloc.allocated_refund_minor,
                            currency=alloc.currency,
                            verification_status=VerificationOutcomeStatus.FAILED,
                            executed=False,
                            message=exc.message,
                        )
                    )
                    break

                pay_span.set_attribute("execution.outcome", res.outcome.value)
                pay_span.set_attribute("execution.idempotent_replay", res.idempotent_replay)
                get_metrics().record_payment_execution(res.outcome.value)
                if res.outcome == ExecutionOutcome.REJECTED:
                    mark_span_error(
                        pay_span,
                        code="provider_rejected",
                        message="Provider rejected refund execution.",
                    )

            if res.outcome == ExecutionOutcome.SUCCESS:
                leg_status = VerificationOutcomeStatus.SUCCEEDED
                leg_executed = True
            elif res.outcome == ExecutionOutcome.PENDING:
                leg_status = VerificationOutcomeStatus.PENDING
                leg_executed = False
            elif res.outcome == ExecutionOutcome.REJECTED:
                leg_status = VerificationOutcomeStatus.FAILED
                leg_executed = False
            else:
                leg_status = VerificationOutcomeStatus.UNKNOWN
                leg_executed = False

            self._record_audit(
                workflow_id=workflow_id,
                customer_id=customer_id,
                event_type="execution_outcome",
                proposal_fingerprint=expected_fp,
                metadata={
                    "payment_id": alloc.payment_id,
                    "verification_status": leg_status.value,
                    "provider_reference": res.provider_refund_reference,
                    "idempotent_replay": res.idempotent_replay,
                },
                ignore_failure=True,
            )
            allocation_results.append(
                RefundAllocationExecutionItem(
                    payment_id=alloc.payment_id,
                    provider_reference=res.provider_refund_reference,
                    idempotency_key=leg_idem_key,
                    amount_minor=res.amount_minor,
                    currency=res.currency,
                    verification_status=leg_status,
                    executed=leg_executed,
                    idempotent_replay=res.idempotent_replay,
                    message=res.message,
                )
            )
            if leg_status != VerificationOutcomeStatus.SUCCEEDED:
                break

        first_leg = allocation_results[0]
        if len(allocation_results) == 1 and not is_split:
            return SafeExecutionResult(
                executed=first_leg.executed,
                verification_status=first_leg.verification_status,
                action_type=ResolutionType.REFUND,
                idempotency_key=first_leg.idempotency_key,
                provider_reference=first_leg.provider_reference,
                payment_id=first_leg.payment_id,
                amount_minor=first_leg.amount_minor,
                currency=first_leg.currency,
                idempotent_replay=first_leg.idempotent_replay,
                message=first_leg.message,
                allocations=allocation_results,
            )

        statuses = [leg.verification_status for leg in allocation_results]
        if (
            len(allocation_results) == len(recalc.payment_allocation)
            and all(s == VerificationOutcomeStatus.SUCCEEDED for s in statuses)
        ):
            agg_status = VerificationOutcomeStatus.SUCCEEDED
            agg_executed = True
            agg_amount = sum(leg.amount_minor for leg in allocation_results)
            agg_message = (
                f"Executed split refund across {len(allocation_results)} payments "
                f"({agg_amount} {recalc.currency})."
            )
        elif VerificationOutcomeStatus.UNKNOWN in statuses:
            agg_status = VerificationOutcomeStatus.UNKNOWN
            agg_executed = False
            agg_amount = sum(
                leg.amount_minor for leg in allocation_results if leg.executed
            )
            agg_message = (
                f"Split refund partially halted: {sum(1 for l in allocation_results if l.executed)}"
                f"/{len(recalc.payment_allocation)} payment legs succeeded; remaining outcome is unknown."
            )
        elif VerificationOutcomeStatus.PENDING in statuses:
            agg_status = VerificationOutcomeStatus.PENDING
            agg_executed = False
            agg_amount = sum(
                leg.amount_minor for leg in allocation_results if leg.executed
            )
            agg_message = (
                f"Split refund pending: {sum(1 for l in allocation_results if l.executed)}"
                f"/{len(recalc.payment_allocation)} payment legs succeeded."
            )
        else:
            agg_status = VerificationOutcomeStatus.FAILED
            agg_executed = False
            agg_amount = sum(
                leg.amount_minor for leg in allocation_results if leg.executed
            )
            agg_message = (
                f"Split refund incomplete: {sum(1 for l in allocation_results if l.executed)}"
                f"/{len(recalc.payment_allocation)} payment legs succeeded; "
                f"last leg failed ({allocation_results[-1].message})."
            )

        return SafeExecutionResult(
            executed=agg_executed,
            verification_status=agg_status,
            action_type=ResolutionType.REFUND,
            idempotency_key=base_idem_key,
            provider_reference=first_leg.provider_reference,
            payment_id=first_leg.payment_id,
            amount_minor=agg_amount,
            currency=recalc.currency,
            idempotent_replay=all(leg.idempotent_replay for leg in allocation_results),
            message=agg_message,
            allocations=allocation_results,
        )

    def execute_replacement_pickup(
        self,
        *,
        authorization: ExecutionAuthorization,
        customer_id: int,
        workflow_id: str,
        order_id: int,
        proposal: ResolutionProposal,
        pickup_address: PickupAddress,
    ) -> SafeExecutionResult:
        """Execute a return pickup for an approved REPLACEMENT proposal."""
        if not isinstance(authorization, ExecutionAuthorization) or not authorization.is_valid():
            raise BusinessRuleViolationError("Valid ExecutionAuthorization is required.")
        if not authorization.approval_id:
            raise BusinessRuleViolationError(
                "Replacement pickup execution requires mandatory human approval_id."
            )
        if authorization.customer_id != customer_id:
            raise OwnershipError("ExecutionAuthorization", workflow_id)
        if authorization.workflow_id != workflow_id:
            raise BusinessRuleViolationError("Authorization workflow_id mismatch.")
        if (
            authorization.action_type != ResolutionType.REPLACEMENT
            or proposal.resolution_type != ResolutionType.REPLACEMENT
        ):
            raise BusinessRuleViolationError("Authorization is not valid for REPLACEMENT.")

        expected_fp = compute_proposal_fingerprint(
            proposal, customer_id=customer_id, workflow_id=workflow_id
        )
        if not hmac.compare_digest(authorization.proposal_fingerprint, expected_fp):
            raise BusinessRuleViolationError("Proposal fingerprint mismatch.")

        if self._shipping_gateway is None:
            raise BusinessRuleViolationError("Shipping gateway is required.")

        authorization.consume()
        idem_key = self._derive_idempotency_key(
            workflow_id, ResolutionType.REPLACEMENT, expected_fp
        )
        gw_auth = create_integration_authorization(
            authorized_by="safe_execution_service",
            authorization_reference=authorization.approval_id,
            authorized=True,
        )

        try:
            res = self._shipping_gateway.create_authorized_return_pickup(
                gw_auth,
                ReturnPickupRequest(
                    order_reference=f"order_{order_id}",
                    customer_reference=f"customer_{customer_id}",
                    pickup_address=pickup_address,
                    idempotency_key=idem_key,
                ),
            )
        except (IntegrationTimeoutError, ProviderUnavailableError) as exc:
            self._record_audit(
                workflow_id=workflow_id,
                customer_id=customer_id,
                event_type="execution_uncertain",
                proposal_fingerprint=expected_fp,
                metadata={"error_code": exc.error_code},
            )
            return SafeExecutionResult(
                executed=False,
                verification_status=VerificationOutcomeStatus.UNKNOWN,
                action_type=ResolutionType.REPLACEMENT,
                idempotency_key=idem_key,
                message="Shipping provider timed out or unavailable; outcome is unknown.",
            )

        v_status = (
            VerificationOutcomeStatus.SUCCEEDED
            if res.outcome == ExecutionOutcome.SUCCESS
            else VerificationOutcomeStatus.FAILED
        )
        self._record_audit(
            workflow_id=workflow_id,
            customer_id=customer_id,
            event_type="execution_outcome",
            proposal_fingerprint=expected_fp,
            metadata={
                "verification_status": v_status.value,
                "tracking_reference": res.tracking_reference,
                "idempotent_replay": res.idempotent_replay,
            },
        )
        return SafeExecutionResult(
            executed=(v_status == VerificationOutcomeStatus.SUCCEEDED),
            verification_status=v_status,
            action_type=ResolutionType.REPLACEMENT,
            idempotency_key=idem_key,
            provider_reference=res.tracking_reference,
            idempotent_replay=res.idempotent_replay,
            message=f"Pickup status: {res.pickup_status.value}",
        )
