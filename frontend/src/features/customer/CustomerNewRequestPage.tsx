import { useId, useMemo, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Badge,
  Button,
  buttonClassName,
  Card,
  ErrorState,
  LoadingState,
  PageHeader,
} from "@/components";
import {
  formatIsoDate,
  formatMinorCurrency,
  getOrderStatusVariant,
} from "@/features/customer/customerFormatters";
import {
  useCreateCustomerWorkflow,
  useCustomerOrders,
} from "@/features/customer/useCustomerQueries";
import { ApiClientError } from "@/lib/apiClient";
import type {
  CustomerWorkflowCreateRequest,
  PolicyCategory,
  RefundItemRequest,
} from "@/types/api";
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
  const descriptionId = useId();
  const orderSelectId = useId();
  const navigate = useNavigate();

  const ordersQuery = useCustomerOrders({ limit: 50, offset: 0 });
  const createMutation = useCreateCustomerWorkflow();

  const [customerRequest, setCustomerRequest] = useState("");
  const [selectedOrderId, setSelectedOrderId] = useState<string>("");
  const [selectedCategories, setSelectedCategories] = useState<PolicyCategory[]>([]);
  const [selectedItemsMap, setSelectedItemsMap] = useState<Record<number, number>>(
    {},
  );
  const [validationError, setValidationError] = useState<string | undefined>();
  const [refundValidationError, setRefundValidationError] = useState<
    string | undefined
  >();
  const [submitError, setSubmitError] = useState<{
    message: string;
    correlationId: string | null;
    retryable: boolean;
  } | null>(null);

  const orders = ordersQuery.data?.orders ?? [];

  const isRefundRequest = selectedCategories.includes("refund");

  const selectedOrder = useMemo(() => {
    if (!selectedOrderId) return undefined;
    const parsedOrderId = Number(selectedOrderId);
    return orders.find((order) => order.order_id === parsedOrderId);
  }, [orders, selectedOrderId]);

  const selectedOrderItems = selectedOrder?.items ?? [];

  const selectedRefundItems: RefundItemRequest[] = useMemo(() => {
    return selectedOrderItems
      .filter((item) => {
        const qty = selectedItemsMap[item.order_item_id];
        return typeof qty === "number" && qty > 0;
      })
      .map((item) => ({
        order_item_id: item.order_item_id,
        quantity: selectedItemsMap[item.order_item_id]!,
      }));
  }, [selectedOrderItems, selectedItemsMap]);

  const selectedSubtotalMinor = useMemo(() => {
    return selectedOrderItems.reduce((sum, item) => {
      const qty = selectedItemsMap[item.order_item_id];
      if (!qty || qty <= 0) return sum;
      return sum + item.unit_price_minor * qty;
    }, 0);
  }, [selectedOrderItems, selectedItemsMap]);

  const allItemsSelected =
    selectedOrderItems.length > 0 &&
    selectedOrderItems.every(
      (item) => selectedItemsMap[item.order_item_id] === item.quantity,
    );

  function toggleCategory(category: PolicyCategory) {
    setSelectedCategories((prev) =>
      prev.includes(category)
        ? prev.filter((item) => item !== category)
        : [...prev, category],
    );
    if (refundValidationError) setRefundValidationError(undefined);
  }

  function handleOrderChange(nextOrderId: string) {
    setSelectedOrderId(nextOrderId);
    setSelectedItemsMap({});
    if (refundValidationError) setRefundValidationError(undefined);
  }

  function toggleItemSelection(orderItemId: number, maxQuantity: number) {
    setSelectedItemsMap((prev) => {
      const next = { ...prev };
      if (next[orderItemId] !== undefined) {
        delete next[orderItemId];
      } else {
        next[orderItemId] = Math.min(1, maxQuantity);
      }
      return next;
    });
    if (refundValidationError) setRefundValidationError(undefined);
  }

  function updateItemQuantity(
    orderItemId: number,
    maxQuantity: number,
    nextQuantity: number,
  ) {
    const clamped = Math.min(Math.max(1, nextQuantity), Math.max(1, maxQuantity));
    setSelectedItemsMap((prev) => ({
      ...prev,
      [orderItemId]: clamped,
    }));
    if (refundValidationError) setRefundValidationError(undefined);
  }

  function toggleSelectAllItems() {
    if (allItemsSelected) {
      setSelectedItemsMap({});
    } else {
      const next: Record<number, number> = {};
      for (const item of selectedOrderItems) {
        next[item.order_item_id] = Math.max(1, item.quantity);
      }
      setSelectedItemsMap(next);
    }
    if (refundValidationError) setRefundValidationError(undefined);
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
        `Request description must not exceed ${MAX_REQUEST_LENGTH} characters.`,
      );
      return;
    }

    if (isRefundRequest) {
      if (!selectedOrderId) {
        setRefundValidationError("Please select an order for your refund request.");
        return;
      }
      if (selectedRefundItems.length === 0) {
        setRefundValidationError("Please select at least one item to refund.");
        return;
      }
    }

    setValidationError(undefined);
    setRefundValidationError(undefined);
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
    if (isRefundRequest && selectedRefundItems.length > 0) {
      payload.selected_refund_items = selectedRefundItems;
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

  return (
    <div className={styles.stack}>
      <PageHeader
        eyebrow="Customer Portal"
        title="Submit Support Request"
        description="Provide details about your issue so ResolveAI can investigate, check policies, and propose a resolution."
        actions={
          <Link
            to="/customer/requests"
            className={buttonClassName("secondary", "sm")}
          >
            Back to Requests
          </Link>
        }
      />

      <div className={styles.splitLayout}>
        <Card>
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
                onChange={(e) => handleOrderChange(e.target.value)}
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
              {ordersQuery.isLoading ? (
                <p className={styles.refundItemMeta} role="status">
                  Loading your orders...
                </p>
              ) : ordersQuery.isError ? (
                <div className={styles.fieldFooter} role="alert">
                  <span>
                    Unable to load your orders. You can still submit without an
                    order reference.
                  </span>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => void ordersQuery.refetch()}
                  >
                    Retry
                  </Button>
                </div>
              ) : orders.length === 0 ? (
                <p className={styles.refundItemMeta}>
                  No orders found for your account.
                </p>
              ) : null}
            </div>

            <fieldset className={styles.fieldset}>
              <legend className={styles.fieldLabel}>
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

            {isRefundRequest ? (
              <div className={styles.refundItemsPanel}>
                <div className={styles.refundItemsHeader}>
                  <span className={styles.fieldLabel}>Refund Item Selection</span>
                  {selectedOrderItems.length > 0 ? (
                    <label className={styles.refundItemLabel}>
                      <input
                        type="checkbox"
                        checked={allItemsSelected}
                        disabled={createMutation.isPending}
                        onChange={toggleSelectAllItems}
                      />
                      <span>Select all items</span>
                    </label>
                  ) : null}
                </div>

                {!selectedOrderId ? (
                  <p className={styles.refundItemMeta}>
                    Select an order above to choose items for your refund request.
                  </p>
                ) : selectedOrderItems.length === 0 ? (
                  <p className={styles.refundItemMeta}>
                    No order items are available for this order.
                  </p>
                ) : (
                  <>
                    {selectedOrderItems.map((item) => {
                      const selectedQty = selectedItemsMap[item.order_item_id];
                      const isChecked = selectedQty !== undefined;
                      const qtyOptions = Array.from(
                        { length: item.quantity },
                        (_, idx) => idx + 1,
                      );
                      return (
                        <div key={item.order_item_id} className={styles.refundItemRow}>
                          <label className={styles.refundItemLabel}>
                            <input
                              type="checkbox"
                              checked={isChecked}
                              disabled={createMutation.isPending}
                              onChange={() =>
                                toggleItemSelection(item.order_item_id, item.quantity)
                              }
                            />
                            <span>{item.product_name}</span>
                            <span className={styles.refundItemMeta}>
                              (
                              {formatMinorCurrency(
                                item.unit_price_minor,
                                selectedOrder?.currency ?? "INR",
                              )}{" "}
                              each · max {item.quantity})
                            </span>
                          </label>
                          {isChecked ? (
                            <div className={styles.refundItemQty}>
                              <label htmlFor={`qty-${item.order_item_id}`}>Qty</label>
                              <select
                                id={`qty-${item.order_item_id}`}
                                aria-label={`Quantity for ${item.product_name}`}
                                className={styles.refundQtySelect}
                                value={selectedQty}
                                disabled={createMutation.isPending}
                                onChange={(e) =>
                                  updateItemQuantity(
                                    item.order_item_id,
                                    item.quantity,
                                    Number(e.target.value),
                                  )
                                }
                              >
                                {qtyOptions.map((qty) => (
                                  <option key={qty} value={qty}>
                                    {qty}
                                  </option>
                                ))}
                              </select>
                            </div>
                          ) : null}
                        </div>
                      );
                    })}
                    <div className={styles.refundSubtotalBar}>
                      <span>Selected Subtotal (Estimated)</span>
                      <span>
                        {formatMinorCurrency(
                          selectedSubtotalMinor,
                          selectedOrder?.currency ?? "INR",
                        )}
                      </span>
                    </div>
                  </>
                )}

                {refundValidationError ? (
                  <p className={styles.fieldError} role="alert">
                    {refundValidationError}
                  </p>
                ) : null}
              </div>
            ) : null}

            {createMutation.isPending ? (
              <LoadingState label="Submitting your support request..." />
            ) : null}

            <div className={styles.formActions}>
              <Button
                variant="ghost"
                disabled={createMutation.isPending}
                onClick={() => navigate("/customer/requests")}
              >
                Cancel
              </Button>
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

        <aside className={styles.stickyAside} aria-label="Request summary">
          <Card title="Request Summary" subtitle="Review your selections before submitting.">
            <div className={styles.summaryList}>
              <div className={styles.summaryRow}>
                <span className={styles.summaryKey}>Order</span>
                <span className={styles.summaryVal}>
                  {selectedOrder ? `Order #${selectedOrder.order_id}` : "Not selected"}
                </span>
              </div>
              {selectedOrder ? (
                <div className={styles.summaryRow}>
                  <span className={styles.summaryKey}>Order Status</span>
                  <Badge variant={getOrderStatusVariant(selectedOrder.status)}>
                    {selectedOrder.status}
                  </Badge>
                </div>
              ) : null}
              <div className={styles.summaryRow}>
                <span className={styles.summaryKey}>Categories</span>
                <span className={styles.summaryVal}>
                  {selectedCategories.length > 0
                    ? selectedCategories
                        .map(
                          (cat) =>
                            POLICY_CATEGORY_OPTIONS.find((opt) => opt.value === cat)
                              ?.label ?? cat,
                        )
                        .join(", ")
                    : "Auto-detected"}
                </span>
              </div>
              {isRefundRequest && selectedRefundItems.length > 0 ? (
                <div className={styles.summaryRow}>
                  <span className={styles.summaryKey}>Refund Items</span>
                  <span className={styles.summaryVal}>
                    {selectedRefundItems.length} selected
                  </span>
                </div>
              ) : null}
            </div>
          </Card>

          <Card title="What Happens Next">
            <ol className={styles.guideList}>
              <li>ResolveAI verifies your order and account facts.</li>
              <li>Relevant company policies are checked against your request.</li>
              <li>A resolution proposal is prepared and routed for approval if required.</li>
            </ol>
          </Card>
        </aside>
      </div>
    </div>
  );
}
