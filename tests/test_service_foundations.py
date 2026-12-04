from collections.abc import Generator
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Customer
from app.db.session import SessionLocal, engine
from app.repositories import (
    CustomerRepository,
    OrderRepository,
    PaymentRepository,
    ReturnRepository,
    TicketRepository,
)
from app.services import (
    BaseService,
    BusinessRuleViolationError,
    DatabaseOperationError,
    OwnershipError,
    RepositoryBundle,
    ResourceNotFoundError,
    ServiceError,
    ValidationError,
    create_repository_bundle,
    get_repository_bundle,
)


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a transactional session that rolls back all test changes."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


class _DemoService(BaseService):
    def __init__(self, bundle: RepositoryBundle) -> None:
        super().__init__(bundle.session)
        self.customers = bundle.customers

    def create_customer(self, name: str, email: str) -> Customer:
        with self.transaction():
            customer = Customer(name=name, email=email)
            return self.customers.add(customer)

    def create_then_fail_business_rule(self, name: str, email: str) -> None:
        with self.transaction():
            self.customers.add(Customer(name=name, email=email))
            raise BusinessRuleViolationError("Simulated business rule failure.")


def test_exception_hierarchy_behavior() -> None:
    not_found = ResourceNotFoundError("Order", 42)
    ownership = OwnershipError("Ticket", 7)
    validation = ValidationError("Invalid input.")
    rule = BusinessRuleViolationError("Outside return window.")
    db_err = DatabaseOperationError("A database operation failed.")

    for exc in (not_found, ownership, validation, rule, db_err):
        assert isinstance(exc, ServiceError)
        assert isinstance(exc, Exception)
        assert exc.message
        assert exc.error_code


def test_repository_bundle_construction_and_fastapi_dependency(
    db_session: Session,
) -> None:
    bundle = create_repository_bundle(db_session)
    assert bundle.session is db_session
    assert isinstance(bundle.customers, CustomerRepository)
    assert isinstance(bundle.orders, OrderRepository)
    assert isinstance(bundle.payments, PaymentRepository)
    assert isinstance(bundle.returns, ReturnRepository)
    assert isinstance(bundle.tickets, TicketRepository)

    # All repositories share the exact same injected Session
    assert bundle.customers.session is db_session
    assert bundle.orders.session is db_session
    assert bundle.payments.session is db_session
    assert bundle.returns.session is db_session
    assert bundle.tickets.session is db_session

    dep_bundle = get_repository_bundle(session=db_session)
    assert dep_bundle.session is db_session


def test_service_transaction_commits_and_rolls_back_on_error(
    db_session: Session,
) -> None:
    bundle = create_repository_bundle(db_session)
    service = _DemoService(bundle)
    assert service.session is db_session

    created = service.create_customer("Service Ok", "service.ok@example.com")
    assert created.id is not None
    assert bundle.customers.get_by_email("service.ok@example.com") is not None

    # BusinessRuleViolationError rolls back the flushed insert
    with pytest.raises(BusinessRuleViolationError):
        service.create_then_fail_business_rule(
            "Service Rollback", "service.rollback@example.com"
        )
    assert (
        db_session.scalar(
            select(Customer).where(Customer.email == "service.rollback@example.com")
        )
        is None
    )

    # Raw SQLAlchemy IntegrityError is translated to DatabaseOperationError and rolled back
    with pytest.raises(DatabaseOperationError) as exc_info:
        service.create_customer("Duplicate Email", "service.ok@example.com")
    assert "psycopg" not in exc_info.value.message.lower()
    assert "select" not in exc_info.value.message.lower()


def test_services_package_does_not_create_engines_or_sessionmakers() -> None:
    services_dir = Path("app/services")
    for py_file in services_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "create_engine(" not in content
        assert "sessionmaker(" not in content
