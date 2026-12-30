"""Retry policy and transport-attempt accounting."""

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, Self

from openai import APIConnectionError, APIStatusError
from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    NonNegativeInt,
    model_validator,
)

from aiutils.exceptions import InitializationError

from .budget import SpendBudget
from .control import (
    check_cancel,
    check_finite_number,
    check_non_negative_int,
)
from .control import wait as control_wait
from .control import wait_sync as control_sync


class RetryPolicy(Protocol):
    def delay(
        self,
        error: Exception,
        attempt: int,
        *,
        jitter: Callable[[], float] = random.random,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> float | None:
        """Get the delay before a permitted retry.

        Args:
            error: Transport or provider failure.
            attempt: Number of retries already made.
            jitter: Random value source in the range zero to one.
            now: Current UTC time source.

        Returns:
            Delay in seconds, or None when no retry is permitted.
        """
        ...


class _RetryPolicy(BaseModel):
    """Limits for retries after the initial transport attempt.

    Attributes:
        retries: Maximum retries after the initial attempt.
        min_wait: Initial upper limit for a random delay in seconds.
        max_wait: Maximum delay in seconds. Longer provider delays stop retries.
    """

    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    retries: NonNegativeInt = 2
    min_wait: NonNegativeFloat = 0.25
    max_wait: NonNegativeFloat = 30.0

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.min_wait > self.max_wait:
            raise ValueError(
                f"min_wait cannot exceed max_wait, got min_wait={self.min_wait}, max_wait={self.max_wait}."
            )
        return self

    def delay(
        self,
        error: Exception,
        attempt: int,
        *,
        jitter: Callable[[], float] = random.random,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> float | None:

        check_non_negative_int(attempt, "attempt")
        transient = isinstance(
            error, (APIConnectionError, TimeoutError, ConnectionError)
        )
        if isinstance(error, APIStatusError):
            transient = error.status_code == 429 or 500 <= error.status_code < 600
        if not transient or attempt >= self.retries:
            return None
        response = getattr(error, "response", None)
        value = response.headers.get("retry-after") if response is not None else None
        if value is not None:
            delay = _provider_delay(value, now)
            if delay is not None:
                return delay if delay <= self.max_wait else None
        bound = min(self.max_wait, self.min_wait * 2 ** min(attempt, 1000))
        fraction = check_finite_number(jitter(), "jitter")
        if fraction > 1:
            raise ValueError("jitter must be between zero and one.")
        return bound * fraction


def make_retry_policy(
    retries: int = 2, min_wait: float = 0.25, max_wait: float = 30.0
) -> RetryPolicy:
    try:
        return _RetryPolicy(retries=retries, min_wait=min_wait, max_wait=max_wait)
    except Exception as e:
        raise InitializationError("Failed to create RetryPolicy.") from e


def _provider_delay(value, now):
    try:
        seconds = float(value)
    except (ValueError, TypeError):
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                return None
            seconds = max(0.0, (date - now()).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


@dataclass(frozen=True)
class AttemptRecord:
    """Result of one transport attempt.

    Attributes:
        status_code: HTTP status, or None when no status is available.
        error_type: Error class name, or None for a successful attempt.
        duration: Transport duration in seconds, excluding waits.
        retry_delay: Selected retry delay, or None when no retry is permitted.
        capacity_wait: Seconds spent waiting for token capacity.
    """

    status_code: int | None
    error_type: str | None
    duration: float
    retry_delay: float | None
    capacity_wait: float = 0.0


class RequestRunner:
    """Apply one retry policy and budget to transport attempts."""

    def __init__(
        self,
        policy: RetryPolicy,
        *,
        budget: SpendBudget | None = None,
        wait: Callable = control_wait,
        wait_sync: Callable = control_sync,
    ):
        if not callable(wait) or not callable(wait_sync):
            raise TypeError("Retry wait functions must be callable.")
        self.policy = policy
        self.budget = budget
        self._wait = wait
        self._sync = wait_sync
        self._attempts: list[AttemptRecord] = []
        self.cost_usd = 0.0
        self.unresolved_usd = 0.0

    @property
    def attempts(self) -> tuple[AttemptRecord, ...]:
        """Return the attempt records for the current request."""
        return tuple(self._attempts)

    def _reset(self):
        self._attempts.clear()
        self.cost_usd = 0.0
        self.unresolved_usd = 0.0

    def validate(self, input_tokens: int | None, cancel: Any):
        """Check cancellation and the input estimate before a request.

        Args:
            input_tokens: Optional input estimate.
            cancel: Optional cancellation signal.

        Raises:
            ValueError: A budget has no valid input estimate.
        """
        check_cancel(cancel)
        if self.budget is not None or input_tokens is not None:
            check_non_negative_int(input_tokens)

    async def run(self, operation, *, model, input_tokens=None, cancel=None, usage):
        """Run an asynchronous operation with per-attempt accounting.

        Args:
            operation: Transport operation.
            model: Model name.
            input_tokens: Estimated input count when a budget is used.
            cancel: Optional cancellation signal.
            usage: Function that reads reported usage.

        Returns:
            The transport response.
        """
        self._reset()
        self.validate(input_tokens, cancel)
        attempt = 0
        while True:
            charge = None
            if self.budget is not None:
                charge = await self.budget.start_call(
                    model=model, input_tokens=input_tokens, cancel=cancel
                )
            try:
                check_cancel(cancel)
            except BaseException:
                if charge is not None and self.budget is not None:
                    self.budget.release_call(charge=charge)
                raise
            started = time.monotonic()
            try:
                response = await operation()
            except BaseException as error:
                duration = time.monotonic() - started
                delay = self._failure(charge, error, usage, attempt, duration)
                if delay is None:
                    raise
                attempt += 1
                await self._wait(delay, cancel)
                continue
            self._record(charge, response, time.monotonic() - started)
            self._settle(charge, response, usage)
            return response

    def run_sync(self, op, *, model, input_tokens=None, cancel=None, usage):
        """Run a synchronous operation with per-attempt accounting.

        Args:
            op: Transport operation.
            model: Model name.
            input_tokens: Estimated input count when a budget is used.
            cancel: Optional cancellation signal.
            usage: Function that reads reported usage.

        Returns:
            The transport response.
        """
        self._reset()
        self.validate(input_tokens, cancel)
        attempt = 0
        while True:
            charge = None
            if self.budget is not None:
                charge = self.budget.start_sync(
                    model=model, input_tokens=input_tokens, cancel=cancel
                )
            try:
                check_cancel(cancel)
            except BaseException:
                if charge is not None and self.budget is not None:
                    self.budget.release_call(charge=charge)
                raise
            started = time.monotonic()
            try:
                response = op()
            except BaseException as error:
                duration = time.monotonic() - started
                delay = self._failure(charge, error, usage, attempt, duration)
                if delay is None:
                    raise
                attempt += 1
                self._sync(delay, cancel)
                continue
            self._record(charge, response, time.monotonic() - started)
            self._settle(charge, response, usage)
            return response

    def _failure(self, charge, error, usage, attempt, duration):
        delay = None
        try:
            self._settle(charge, error, usage, failed=True)
            if isinstance(error, Exception):
                delay = self.policy.delay(error, attempt)
            return delay
        finally:
            self._record(charge, error, duration, delay)

    def _record(self, charge, response, duration, delay=None):
        status = getattr(response, "status_code", None)
        self._attempts.append(
            AttemptRecord(
                status_code=status,
                error_type=type(response).__name__
                if isinstance(response, BaseException)
                else None,
                duration=duration,
                retry_delay=delay,
                capacity_wait=charge.capacity_wait if charge is not None else 0.0,
            )
        )

    def _settle(self, charge, response, usage, *, failed=False):
        if charge is None or self.budget is None:
            return
        try:
            reported = usage(response)
        except Exception:
            self.unresolved_usd += self.budget.finish_call(charge=charge, usage=None)
            if not failed:
                raise
            return
        cost = self.budget.finish_call(charge=charge, usage=reported)
        if reported is None:
            self.unresolved_usd += cost
        else:
            self.cost_usd += cost


def make_request_runner(
    *,
    policy: RetryPolicy,
    budget: SpendBudget | None = None,
    wait: Callable = control_wait,
    wait_sync: Callable = control_sync,
) -> RequestRunner:
    """Create a request runner.

    Args:
        policy: Retry policy.
        budget: Optional shared budget.
        wait: Asynchronous retry wait function.
        wait_sync: Synchronous retry wait function.

    Returns:
        A request runner with the selected wait functions.

    Raises:
        InitializationError: A wait function is not callable.
    """
    try:
        return RequestRunner(
            policy=policy, budget=budget, wait=wait, wait_sync=wait_sync
        )
    except Exception as e:
        raise InitializationError("Failed to create RequestRunner.") from e
