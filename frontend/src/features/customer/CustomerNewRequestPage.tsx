import { useId, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Button, Card, ErrorState, LoadingState } from "@/components";
import { formatIsoDate, formatMinorCurrency } from "@/features/customer/customerFormatters";
import {
  useCreateCustomerWorkflow,
  useCustomerOrders,
} from "@/features/customer/useCustomerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type { CustomerWorkflowCreateRequest, PolicyCategory } from "@/types/api";
import styles from "./CustomerPages.module.css";

const MAX_REQUEST_LENGTH = 2000;

const POLICY_CATEGORY_OPTIONS: Array<{ value: PolicyCategory; label: string }> = [
  { value: "return", label: "Return" },
  { value: "refund", label: "Refund" },
  { value: "damaged_product", label: "Damaged Product" },
  { value: "cancellation", label: "Cancellation" },
  { value: "warranty", label: "Warranty" },
];

export function CustomerNewRequestPage() {
  const navigate = useNavigate();
  const descriptionId = useId();
  const orderSelectId = useId();

  const ordersQuery = useCustomerOrders({ limit: 50, offset: 0 });
  const createMutation = useCreateCustomerWorkflow();

  const [customerRequest, setCustomerRequest] = useState("");
  const [selectedOrderId, setSelectedOrderId] = useState<string>("");
  const [selectedCategories, setSelectedCategories] = useState<PolicyCategory[]>([]);
  const [validationError, setValidationError] = useState<string | undefined>();
  const [submitError, setSubmitError] = useState<{
    message: string;
    correlationId: string | null;
    retryable: boolean;
  } | null>(null);

  function toggleCategory(category: PolicyCategory) {
    setSelectedCategories((prev) =>
      prev.includes(category)
        ? prev.filter((item) => item !== category)
        : [...prev, category],
    );
  }

  async function submitWorkflow() {
    if (createMutation.isPending) return;

    const trimmed = customerRequest.trim();
    if (!trimmed) {
      setValidationError("Please describe your support issue.");
      return;
    }
    if (trimmed.length > MAX_REQUEST_LENGTH) {
      setValidationError(
        `Description must not exceed ${MAX_REQUEST_LENGTH} characters.`,
      );
      return;
    }

    setValidationError(undefined);
    setSubmitError(null);

    const payload: CustomerWorkflowCreateRequest = {
      customer_request: trimmed,
    };
    if (selectedOrderId) {
      const parsedOrderId = Number(selectedOrderId);
      if (Number.isInteger(parsedOrderId) && parsedOrderId > 0) {
        payload.order_id = parsedOrderId;
      }
    }
    if (selectedCategories.length > 0) {
      payload.requested_policy_categories = selectedCategories;
    }

    try {
      const created = await createMutation.mutateAsync(payload);
      navigate(`/customer/requests/${created.thread_id}`, {
        replace: true,
        state: { initialWorkflow: created },
      });
    } catch (err) {
      if (err instanceof ApiClientError) {
        setSubmitError({
          message: err.message,
          correlationId: err.correlationId,
          retryable: err.code === "network_error",
        });
      } else {
        setSubmitError({
          message: "Unable to submit your support request. Please try again.",
          correlationId: null,
          retryable: true,
        });
      }
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitWorkflow();
  }

  const orders = ordersQuery.data?.orders ?? [];

  return (
    <Card
      title="Submit Support Request"
      subtitle="Provide details about your issue so ResolveAI can investigate and propose a resolution."
      actions={
        <Link to="/customer/requests">
          <Button variant="secondary" size="sm">
            Back to Requests
          </Button>
        </Link>
      }
    >
      <form onSubmit={handleSubmit} noValidate className={styles.form}>
        {submitError ? (
          <ErrorState
            title="Could not submit request"
            message={submitError.message}
            correlationId={submitError.correlationId}
            onRetry={submitError.retryable ? () => void submitWorkflow() : undefined}
          />
        ) : null}

        <div className={styles.fieldGroup}>
          <label htmlFor={descriptionId} className={styles.fieldLabel}>
            Problem Description
          </label>
          <textarea
            id={descriptionId}
            name="customer_request"
            className={[
              styles.textarea,
              validationError ? styles.inputInvalid : "",
            ]
              .filter(Boolean)
              .join(" ")}
            placeholder="Describe what happened, which item is affected, and what outcome you are requesting..."
            value={customerRequest}
            maxLength={MAX_REQUEST_LENGTH}
            disabled={createMutation.isPending}
            aria-invalid={validationError ? true : undefined}
            aria-describedby={`${descriptionId}-hint`}
            onChange={(e) => {
              setCustomerRequest(e.target.value);
              if (validationError) setValidationError(undefined);
            }}
          />
          <div className={styles.fieldFooter}>
            {validationError ? (
              <p className={styles.fieldError} role="alert">
                {validationError}
              </p>
            ) : (
              <span id={`${descriptionId}-hint`}>
                Include order context or item details to speed up resolution.
              </span>
            )}
            <span>
              {customerRequest.length} / {MAX_REQUEST_LENGTH}
            </span>
          </div>
        </div>

        <div className={styles.fieldGroup}>
          <label htmlFor={orderSelectId} className={styles.fieldLabel}>
            Order Reference (Optional)
          </label>
          <select
            id={orderSelectId}
            name="order_id"
            className={styles.select}
            value={selectedOrderId}
            disabled={createMutation.isPending}
            onChange={(e) => setSelectedOrderId(e.target.value)}
          >
            <option value="">No specific order</option>
            {orders.map((order) => (
              <option key={order.order_id} value={String(order.order_id)}>
                Order #{order.order_id} · {order.status} ·{" "}
                {formatMinorCurrency(order.total_amount_minor, order.currency)} ·{" "}
                {formatIsoDate(order.created_at)}
              </option>
            ))}
          </select>
        </div>

        <fieldset
          className={styles.fieldGroup}
          style={{ border: "none", margin: 0, padding: 0 }}
        >
          <legend className={styles.fieldLabel} style={{ marginBottom: "0.25rem" }}>
            Policy Categories (Optional)
          </legend>
          <div className={styles.categoryGrid}>
            {POLICY_CATEGORY_OPTIONS.map((option) => (
              <label key={option.value} className={styles.categoryChip}>
                <input
                  type="checkbox"
                  checked={selectedCategories.includes(option.value)}
                  disabled={createMutation.isPending}
                  onChange={() => toggleCategory(option.value)}
                />
                <span>{option.label}</span>
              </label>
            ))}
          </div>
        </fieldset>

        {createMutation.isPending ? (
          <LoadingState label="Submitting your support request..." />
        ) : null}

        <div className={styles.formActions}>
          <Link to="/customer/requests">
            <Button variant="ghost" disabled={createMutation.isPending}>
              Cancel
            </Button>
          </Link>
          <Button
            type="submit"
            variant="primary"
            loading={createMutation.isPending}
            disabled={createMutation.isPending}
          >
            {createMutation.isPending ? "Submitting..." : "Submit Support Request"}
          </Button>
        </div>
      </form>
    </Card>
  );
}
