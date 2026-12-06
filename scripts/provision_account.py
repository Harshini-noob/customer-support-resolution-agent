from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.auth import AuthService  # noqa: E402
from app.core.exceptions import ServiceError  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402


def _read_password(*, from_stdin: bool) -> str:
    if from_stdin:
        raw = sys.stdin.readline().rstrip("\r\n")
        if not raw:
            raise ValueError("Password on stdin must not be empty.")
        return raw

    first = getpass.getpass("Password: ")
    confirm = getpass.getpass("Confirm password: ")
    if first != confirm:
        raise ValueError("Passwords do not match.")
    if not first:
        raise ValueError("Password must not be empty.")
    return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Administrative CLI for provisioning ResolveAI user accounts."
    )
    subparsers = parser.add_subparsers(dest="role", required=True)

    cust_parser = subparsers.add_parser("customer", help="Provision a CUSTOMER account.")
    cust_parser.add_argument("--email", required=True, help="Normalized customer login email.")
    cust_parser.add_argument(
        "--customer-id",
        type=int,
        required=True,
        help="Existing customer primary key in customers table.",
    )
    cust_parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read password from stdin instead of interactive prompt.",
    )
    cust_parser.add_argument(
        "--inactive",
        action="store_true",
        help="Create account in disabled state.",
    )

    rev_parser = subparsers.add_parser("reviewer", help="Provision a REVIEWER account.")
    rev_parser.add_argument("--email", required=True, help="Reviewer login email.")
    rev_parser.add_argument(
        "--reviewer-id",
        required=True,
        help="Unique trusted reviewer identifier (e.g., rev_integration_01).",
    )
    rev_parser.add_argument(
        "--reviewer-role",
        default="support_supervisor",
        help="Reviewer role label (default: support_supervisor).",
    )
    rev_parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read password from stdin instead of interactive prompt.",
    )
    rev_parser.add_argument(
        "--inactive",
        action="store_true",
        help="Create account in disabled state.",
    )

    reset_parser = subparsers.add_parser(
        "reset-password",
        help="Reset password for an existing user account.",
    )
    reset_parser.add_argument(
        "--account-id",
        type=int,
        required=True,
        help="Existing user_accounts primary key.",
    )
    reset_parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read new password from stdin instead of interactive prompt.",
    )

    args = parser.parse_args(argv)
    try:
        password = _read_password(from_stdin=args.password_stdin)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    with SessionLocal() as session:
        service = AuthService(session)
        try:
            if args.role == "customer":
                account = service.provision_customer_account(
                    email=args.email,
                    password=password,
                    customer_id=args.customer_id,
                    is_active=not args.inactive,
                )
            elif args.role == "reviewer":
                account = service.provision_reviewer_account(
                    email=args.email,
                    password=password,
                    reviewer_id=args.reviewer_id,
                    reviewer_role=args.reviewer_role,
                    is_active=not args.inactive,
                )
            else:
                account = service.reset_password(
                    account_id=args.account_id,
                    new_password=password,
                )
            session.commit()
        except ServiceError as exc:
            session.rollback()
            action_label = "Password reset" if args.role == "reset-password" else "Provisioning"
            print(f"{action_label} rejected: {exc.message}", file=sys.stderr)
            return 1
        except Exception as exc:
            session.rollback()
            print(f"Operation failed ({exc.__class__.__name__}).", file=sys.stderr)
            return 1

        if args.role == "reset-password":
            print(
                f"Reset password for {account.role.value} account "
                f"(account_id={account.id}, is_active={account.is_active}, "
                f"customer_id={account.customer_id}, reviewer_id={account.reviewer_id})."
            )
        else:
            print(
                f"Provisioned {account.role.value} account "
                f"(account_id={account.id}, is_active={account.is_active}, "
                f"customer_id={account.customer_id}, reviewer_id={account.reviewer_id})."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
