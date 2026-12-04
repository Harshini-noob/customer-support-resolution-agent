from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.services.exceptions import DatabaseOperationError, ServiceError


class BaseService:
    """Lightweight foundation for synchronous business services."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._logger = logging.getLogger(self.__class__.__module__)

    @property
    def session(self) -> Session:
        """Return the injected SQLAlchemy Session."""
        return self._session

    @property
    def logger(self) -> logging.Logger:
        """Return the service logger."""
        return self._logger

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        """Manage an explicit transaction boundary for a service operation.

        Commits on normal completion. Rolls back on any exception, logs a safe
        failure summary without sensitive data, and translates raw SQLAlchemy
        errors into DatabaseOperationError so database internals are never leaked.
        """
        try:
            yield self._session
            self._session.commit()
        except ServiceError:
            self._session.rollback()
            raise
        except SQLAlchemyError as exc:
            self._session.rollback()
            self._logger.error(
                "Database operation failed in %s (%s).",
                self.__class__.__name__,
                exc.__class__.__name__,
            )
            raise DatabaseOperationError(
                "A database operation failed while processing the request."
            ) from exc
        except Exception as exc:
            self._session.rollback()
            self._logger.error(
                "Unexpected error in %s (%s).",
                self.__class__.__name__,
                exc.__class__.__name__,
            )
            raise
