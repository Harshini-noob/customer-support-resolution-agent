from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

# Allow running directly as `python scripts/seed.py` from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.models import (  # noqa: E402
    Customer,
    InspectionStatus,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    Return,
    ReturnStatus,
    Ticket,
    TicketCategory,
    TicketStatus,
)
from app.db.session import SessionLocal  # noqa: E402


@dataclass(frozen=True)
class SeedSummary:
    customers_created: int
    orders_created: int
    order_items_created: int
    payments_created: int
    returns_created: int
    tickets_created: int


def _get_or_create_customer(
    session: Session,
    *,
    name: str,
    email: str,
    created_at: datetime,
) -> tuple[Customer, bool]:
    existing = session.scalar(select(Customer).where(Customer.email == email))
    if existing is not None:
        return existing, False

    customer = Customer(
        name=name,
        email=email,
        created_at=created_at,
        updated_at=created_at,
    )
    session.add(customer)
    session.flush()
    return customer, True


def seed_database(session: Session) -> SeedSummary:
    """Insert deterministic synthetic ResolveAI data idempotently inside a transaction."""
    now = datetime.now(UTC)

    customers_spec = [
        ("aarav", "Aarav Sharma", "aarav.sharma@resolveai-demo.in", now - timedelta(days=60)),
        ("priya", "Priya Nair", "priya.nair@resolveai-demo.in", now - timedelta(days=50)),
        ("rohan", "Rohan Verma", "rohan.verma@resolveai-demo.in", now - timedelta(days=30)),
        ("sneha", "Sneha Kulkarni", "sneha.kulkarni@resolveai-demo.in", now - timedelta(days=20)),
        ("vikram", "Vikram Patel", "vikram.patel@resolveai-demo.in", now - timedelta(days=10)),
    ]

    customers_by_key: dict[str, Customer] = {}
    customers_created = 0
    for key, name, email, created_at in customers_spec:
        customer, created = _get_or_create_customer(
            session, name=name, email=email, created_at=created_at
        )
        customers_by_key[key] = customer
        if created:
            customers_created += 1

    orders_spec = [
        {
            "key": "O1",
            "customer_key": "aarav",
            "status": OrderStatus.PAID,
            "currency": "INR",
            "created_at": now - timedelta(days=1),
            "items": [
                ("SKU-AUDIO-ANC1", "VoltSound ANC Headphones", 1, 1499900),
                ("SKU-ACC-CASE01", "HardShell Travel Case", 1, 149900),
            ],
            "payments": [
                ("pay_seed_o1_captured", PaymentStatus.CAPTURED, 1649800),
            ],
            "return": None,
        },
        {
            "key": "O2",
            "customer_key": "aarav",
            "status": OrderStatus.SHIPPED,
            "currency": "INR",
            "created_at": now - timedelta(days=3),
            "items": [
                ("SKU-KEY-MECH75", "TactilePro 75% Mechanical Keyboard", 1, 899900),
            ],
            "payments": [
                ("pay_seed_o2_captured", PaymentStatus.CAPTURED, 899900),
            ],
            "return": None,
        },
        {
            "key": "O3",
            "customer_key": "aarav",
            "status": OrderStatus.DELIVERED,
            "currency": "INR",
            "created_at": now - timedelta(days=8),
            "delivered_at": now - timedelta(days=5),
            "items": [
                ("SKU-MON-27QHD", "PixelEdge 27-inch QHD Monitor", 1, 2499900),
                ("SKU-CBL-USBC2M", "Braided USB-C 100W Cable (2m)", 2, 99900),
            ],
            "payments": [
                ("pay_seed_o3_captured", PaymentStatus.CAPTURED, 2699700),
            ],
            "return": (
                ReturnStatus.RECEIVED,
                InspectionStatus.PENDING,
                now - timedelta(days=1),
            ),
        },
        {
            "key": "O4",
            "customer_key": "priya",
            "status": OrderStatus.DELIVERED,
            "currency": "INR",
            "created_at": now - timedelta(days=45),
            "delivered_at": now - timedelta(days=42),
            "items": [
                ("SKU-EAR-TWS02", "AeroBuds Pro Wireless Earbuds", 1, 699900),
            ],
            "payments": [
                ("pay_seed_o4_captured", PaymentStatus.CAPTURED, 699900),
            ],
            "return": (
                ReturnStatus.REJECTED,
                InspectionStatus.FAILED,
                None,
            ),
        },
        {
            "key": "O5",
            "customer_key": "priya",
            "status": OrderStatus.DELIVERED,
            "currency": "INR",
            "created_at": now - timedelta(days=12),
            "delivered_at": now - timedelta(days=9),
            "items": [
                ("SKU-CAM-4KWEB", "StreamCam 4K Webcam", 1, 1199900),
                ("SKU-LGT-RING10", "DeskGlow 10-inch Ring Light", 1, 299900),
            ],
            "payments": [
                ("pay_seed_o5_part_refund", PaymentStatus.PARTIALLY_REFUNDED, 1499800, 299900),
            ],
            "return": (
                ReturnStatus.COMPLETED,
                InspectionStatus.PASSED,
                now - timedelta(days=4),
            ),
        },
        {
            "key": "O6",
            "customer_key": "rohan",
            "status": OrderStatus.PROCESSING,
            "currency": "INR",
            "created_at": now - timedelta(days=2),
            "items": [
                ("SKU-SSD-NVME2T", "HyperDrive 2TB NVMe SSD", 1, 1599900),
            ],
            "payments": [
                ("pay_seed_o6_failed_1", PaymentStatus.FAILED, 1599900),
                ("pay_seed_o6_captured_2", PaymentStatus.CAPTURED, 1599900),
            ],
            "return": None,
        },
        {
            "key": "O7",
            "customer_key": "sneha",
            "status": OrderStatus.DELIVERED,
            "currency": "INR",
            "created_at": now - timedelta(days=6),
            "delivered_at": now - timedelta(days=3),
            "items": [
                ("SKU-HUB-USB8P", "OmniDock 8-in-1 USB-C Hub", 1, 449900),
                ("SKU-MOU-ERGO1", "GlidePro Ergonomic Mouse", 1, 349900),
            ],
            "payments": [
                ("pay_seed_o7_captured", PaymentStatus.CAPTURED, 799800),
            ],
            "return": (
                ReturnStatus.IN_TRANSIT,
                InspectionStatus.PENDING,
                None,
            ),
        },
        {
            "key": "O8",
            "customer_key": "vikram",
            "status": OrderStatus.PENDING,
            "currency": "INR",
            "created_at": now - timedelta(days=1),
            "items": [
                ("SKU-SPK-BT360", "BoomCore 360 Bluetooth Speaker", 1, 549900),
            ],
            "payments": [
                ("pay_seed_o8_failed", PaymentStatus.FAILED, 549900),
            ],
            "return": None,
        },
    ]

    orders_by_key: dict[str, Order] = {}
    orders_created = 0
    order_items_created = 0
    payments_created = 0
    returns_created = 0

    for spec in orders_spec:
        customer = customers_by_key[spec["customer_key"]]
        total_amount_minor = sum(qty * price for _, _, qty, price in spec["items"])
        payment_refs = [p[0] for p in spec["payments"]]

        # Locate existing seeded order via any of its payment references, or by
        # deterministic (customer_id, total_amount_minor, currency) if payments were removed.
        existing_payment = session.scalar(
            select(Payment).where(Payment.provider_reference.in_(payment_refs))
        )
        if existing_payment is not None:
            order = existing_payment.order
        else:
            order = session.scalar(
                select(Order).where(
                    Order.customer_id == customer.id,
                    Order.total_amount_minor == total_amount_minor,
                    Order.currency == spec["currency"],
                )
            )

        if order is None:
            order = Order(
                customer_id=customer.id,
                status=spec["status"],
                currency=spec["currency"],
                total_amount_minor=total_amount_minor,
                delivered_at=spec.get("delivered_at"),
                created_at=spec["created_at"],
                updated_at=spec["created_at"],
            )
            session.add(order)
            session.flush()
            orders_created += 1
        elif order.delivered_at is None and spec.get("delivered_at") is not None:
            order.delivered_at = spec["delivered_at"]

        orders_by_key[spec["key"]] = order

        for product_id, product_name, qty, unit_price in spec["items"]:
            existing_item = session.scalar(
                select(OrderItem).where(
                    OrderItem.order_id == order.id,
                    OrderItem.product_id == product_id,
                )
            )
            if existing_item is None:
                session.add(
                    OrderItem(
                        order_id=order.id,
                        product_id=product_id,
                        product_name=product_name,
                        quantity=qty,
                        unit_price_minor=unit_price,
                    )
                )
                order_items_created += 1

        for payment_entry in spec["payments"]:
            provider_ref, pay_status, amount_minor = payment_entry[:3]
            refunded_minor = payment_entry[3] if len(payment_entry) > 3 else 0
            existing_pay = session.scalar(
                select(Payment).where(Payment.provider_reference == provider_ref)
            )
            if existing_pay is None:
                session.add(
                    Payment(
                        order_id=order.id,
                        provider_reference=provider_ref,
                        status=pay_status,
                        amount_minor=amount_minor,
                        refunded_amount_minor=refunded_minor,
                        currency=spec["currency"],
                        created_at=spec["created_at"],
                    )
                )
                payments_created += 1
            elif (
                refunded_minor > 0
                and existing_pay.refunded_amount_minor == 0
            ):
                existing_pay.refunded_amount_minor = refunded_minor

        if spec["return"] is not None:
            ret_status, insp_status, received_at = spec["return"]
            existing_return = session.scalar(
                select(Return).where(Return.order_id == order.id)
            )
            if existing_return is None:
                session.add(
                    Return(
                        order_id=order.id,
                        status=ret_status,
                        inspection_status=insp_status,
                        received_at=received_at,
                        created_at=spec["created_at"] + timedelta(days=1),
                    )
                )
                returns_created += 1

    tickets_spec = [
        (
            "aarav",
            "O1",
            TicketCategory.ORDER_ISSUE,
            TicketStatus.OPEN,
            "[SEED-T1] Order paid yesterday; awaiting dispatch tracking number.",
        ),
        (
            "aarav",
            "O3",
            TicketCategory.DAMAGED_ITEM,
            TicketStatus.IN_PROGRESS,
            "[SEED-T2] Monitor arrived with dead pixels; return received and awaiting warehouse inspection.",
        ),
        (
            "priya",
            "O4",
            TicketCategory.RETURN_REQUEST,
            TicketStatus.AWAITING_APPROVAL,
            "[SEED-T3] Customer requesting exception return for earbuds delivered 45 days ago.",
        ),
        (
            "priya",
            "O5",
            TicketCategory.REFUND_REQUEST,
            TicketStatus.RESOLVED,
            "[SEED-T4] Partial refund processed for returned DeskGlow Ring Light.",
        ),
        (
            "rohan",
            "O6",
            TicketCategory.BILLING,
            TicketStatus.CLOSED,
            "[SEED-T5] Initial card payment failed due to bank timeout; retry succeeded.",
        ),
        (
            "vikram",
            None,
            TicketCategory.WARRANTY,
            TicketStatus.OPEN,
            "[SEED-T6] Pre-purchase inquiry regarding 2-year extended warranty on BoomCore speakers.",
        ),
    ]

    tickets_created = 0
    for customer_key, order_key, category, status, summary in tickets_spec:
        customer = customers_by_key[customer_key]
        existing_ticket = session.scalar(
            select(Ticket).where(
                Ticket.customer_id == customer.id,
                Ticket.summary == summary,
            )
        )
        if existing_ticket is not None:
            continue

        order_id = orders_by_key[order_key].id if order_key is not None else None
        session.add(
            Ticket(
                customer_id=customer.id,
                order_id=order_id,
                category=category,
                status=status,
                summary=summary,
            )
        )
        tickets_created += 1

    session.flush()
    return SeedSummary(
        customers_created=customers_created,
        orders_created=orders_created,
        order_items_created=order_items_created,
        payments_created=payments_created,
        returns_created=returns_created,
        tickets_created=tickets_created,
    )


def main() -> None:
    with SessionLocal() as session:
        try:
            summary = seed_database(session)
            session.commit()
        except Exception:
            session.rollback()
            raise

    print(
        "Seed complete: "
        f"customers={summary.customers_created}, "
        f"orders={summary.orders_created}, "
        f"order_items={summary.order_items_created}, "
        f"payments={summary.payments_created}, "
        f"returns={summary.returns_created}, "
        f"tickets={summary.tickets_created}"
    )


if __name__ == "__main__":
    main()
