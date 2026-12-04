from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.repositories import (
    CustomerRepository,
    OrderRepository,
    PaymentRepository,
    ReturnRepository,
    TicketRepository,
)


@dataclass(frozen=True)
class RepositoryBundle:
    """Container of repositories sharing a single injected SQLAlchemy Session."""

    session: Session
    customers: CustomerRepository
    orders: OrderRepository
    payments: PaymentRepository
    returns: ReturnRepository
    tickets: TicketRepository


def create_repository_bundle(session: Session) -> RepositoryBundle:
    """Construct all domain repositories using an existing SQLAlchemy Session."""
    return RepositoryBundle(
        session=session,
        customers=CustomerRepository(session),
        orders=OrderRepository(session),
        payments=PaymentRepository(session),
        returns=ReturnRepository(session),
        tickets=TicketRepository(session),
    )


def get_repository_bundle(
    session: Session = Depends(get_db),
) -> RepositoryBundle:
    """FastAPI dependency providing repositories bound to the request Session."""
    return create_repository_bundle(session)
