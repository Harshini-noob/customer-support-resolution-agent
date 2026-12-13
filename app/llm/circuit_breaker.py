from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from threading import Lock
from time import monotonic
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CircuitState(StrEnum):
    """Circuit breaker states for an LLM provider."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerConfig(BaseModel):
    """Bounded configuration for an LLM provider circuit breaker."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    failure_threshold: int = Field(default=3, ge=1, le=20)
    cooldown_seconds: float = Field(default=30.0, gt=0.0, le=600.0)
    half_open_max_probes: int = Field(default=1, ge=1, le=5)


class CircuitBreaker:
    """Thread-safe and async-safe circuit breaker for transient LLM provider failures."""

    def __init__(
        self,
        *,
        name: str = "primary",
        config: CircuitBreakerConfig | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._name = name
        self._config = config or CircuitBreakerConfig()
        self._clock_fn = clock_fn if clock_fn is not None else monotonic
        self._lock = Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0
        self._opened_count = 0
        self._short_circuited_count = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition_to_half_open_locked()
            return self._state

    def _maybe_transition_to_half_open_locked(self) -> None:
        if self._state == CircuitState.OPEN and self._opened_at is not None:
            if (self._clock_fn() - self._opened_at) >= self._config.cooldown_seconds:
                self._state = CircuitState.HALF_OPEN
                self._half_open_in_flight = 0

    def allow_primary_request(self) -> tuple[bool, bool]:
        """Return (allowed, is_half_open_probe) without flooding OPEN or HALF_OPEN providers."""
        with self._lock:
            self._maybe_transition_to_half_open_locked()
            if self._state == CircuitState.CLOSED:
                return True, False
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_in_flight < self._config.half_open_max_probes:
                    self._half_open_in_flight += 1
                    return True, True
                self._short_circuited_count += 1
                return False, False
            self._short_circuited_count += 1
            return False, False

    def record_success(self, *, is_half_open_probe: bool = False) -> None:
        """Close the circuit and reset failure counters after a successful primary call."""
        del is_half_open_probe
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = 0

    def record_eligible_failure(self, *, is_half_open_probe: bool = False) -> None:
        """Record an eligible transient provider availability failure."""
        with self._lock:
            if self._state == CircuitState.HALF_OPEN or is_half_open_probe:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock_fn()
                self._half_open_in_flight = 0
                self._opened_count += 1
                return

            self._failure_count += 1
            if self._failure_count >= self._config.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock_fn()
                self._opened_count += 1

    def release_probe_without_tripping(self, *, is_half_open_probe: bool = False) -> None:
        """Release a half-open probe slot on non-eligible errors (e.g. auth/validation)."""
        if not is_half_open_probe:
            return
        with self._lock:
            if self._half_open_in_flight > 0:
                self._half_open_in_flight -= 1

    def snapshot(self) -> dict[str, Any]:
        """Return a safe diagnostic snapshot of circuit breaker state and counters."""
        with self._lock:
            self._maybe_transition_to_half_open_locked()
            return {
                "name": self._name,
                "state": self._state.value,
                "failure_count": self._failure_count,
                "opened_count": self._opened_count,
                "short_circuited_count": self._short_circuited_count,
                "half_open_in_flight": self._half_open_in_flight,
            }


_REGISTRY_LOCK = Lock()
_CIRCUIT_BREAKERS: dict[str, CircuitBreaker] = {}


def get_circuit_breaker(
    key: str, *, config: CircuitBreakerConfig | None = None
) -> CircuitBreaker:
    """Return a shared process-wide CircuitBreaker instance for the given provider key."""
    with _REGISTRY_LOCK:
        existing = _CIRCUIT_BREAKERS.get(key)
        if existing is not None:
            return existing
        created = CircuitBreaker(name=key, config=config)
        _CIRCUIT_BREAKERS[key] = created
        return created


def reset_circuit_breakers() -> None:
    """Clear all registered circuit breakers (intended for automated tests)."""
    with _REGISTRY_LOCK:
        _CIRCUIT_BREAKERS.clear()
