import threading
import time
from collections.abc import Callable
from enum import StrEnum


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(RuntimeError):
    def __init__(self, retry_after_s: float, message: str | None = None) -> None:
        self.retry_after_s = max(0.0, retry_after_s)
        super().__init__(
            message or f"Circuit breaker is open; retry after {self.retry_after_s:.1f}s"
        )


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_s <= 0.0:
            raise ValueError("recovery_timeout_s must be > 0.0")
        self._failure_threshold = failure_threshold
        self._recovery_timeout_s = float(recovery_timeout_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight = False

    @property
    def failure_threshold(self) -> int:
        return self._failure_threshold

    @property
    def recovery_timeout_s(self) -> float:
        return self._recovery_timeout_s

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._refresh_state_locked(self._clock())
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    def _refresh_state_locked(self, now: float) -> None:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (now - self._opened_at) >= self._recovery_timeout_s
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_probe_in_flight = False

    def before_call(self) -> None:
        with self._lock:
            now = self._clock()
            self._refresh_state_locked(now)
            if self._state == CircuitState.OPEN:
                elapsed = 0.0 if self._opened_at is None else now - self._opened_at
                remaining = max(0.0, self._recovery_timeout_s - elapsed)
                raise CircuitBreakerOpenError(remaining)
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_probe_in_flight:
                    raise CircuitBreakerOpenError(
                        self._recovery_timeout_s,
                        "Circuit breaker half-open probe is already in flight",
                    )
                self._half_open_probe_in_flight = True

    def record_success(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_probe_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            now = self._clock()
            self._failure_count += 1
            if (
                self._state == CircuitState.HALF_OPEN
                or self._failure_count >= self._failure_threshold
            ):
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._half_open_probe_in_flight = False

    def release_probe(self) -> None:
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._half_open_probe_in_flight = False

    def reset(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_probe_in_flight = False
