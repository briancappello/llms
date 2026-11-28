"""retry.py -- retry a flaky call with exponential backoff."""
import functools
import random
import time

__all__ = ["Backoff", "RetryError", "retry"]


class RetryError(Exception):
    """Raised when every attempt failed; .attempts and .last describe the failure."""

    def __init__(self, attempts, last):
        super().__init__(f"gave up after {attempts} attempts: {last!r}")
        self.attempts = attempts
        self.last = last


class Backoff:
    """The delay before retry number n (n = 1 for the first retry).

    delay(n) = min(max_delay, base * factor ** (n - 1)), and then, if jitter > 0,
    that value times a random factor drawn uniformly from [1 - jitter, 1 + jitter].
    """

    def __init__(self, base=0.1, factor=2.0, max_delay=10.0, jitter=0.0, rng=None):
        if base < 0 or factor < 1 or max_delay < 0 or not 0 <= jitter <= 1:
            raise ValueError("bad backoff parameters")
        self.base = base
        self.factor = factor
        self.max_delay = max_delay
        self.jitter = jitter
        self.rng = rng or random.Random()

    def delay(self, n):
        if n < 1:
            raise ValueError("n starts at 1")
        if self.base == 0 or self.factor == 1:
            d = min(self.max_delay, self.base)
        else:
            try:
                d = min(self.max_delay, self.base * self.factor ** (n - 1))
            except OverflowError:
                d = self.max_delay
        if self.jitter:
            d *= self.rng.uniform(1 - self.jitter, 1 + self.jitter)
        return d


def retry(attempts=3, retry_on=(Exception,), backoff=None, sleep=time.sleep, on_retry=None):
    """Decorator: call the function up to `attempts` times in total.

    Only exceptions that are instances of `retry_on` are retried; any other
    exception propagates at once, unchanged. Between two attempts the wrapper
    sleeps backoff.delay(n) seconds, n = 1 before the second attempt. When every
    attempt failed, it raises RetryError(attempts, last) from the last exception.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    backoff = backoff or Backoff()

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            last = None
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except retry_on as e:
                    last = e
                    if attempt == attempts:
                        break
                    d = backoff.delay(attempt)
                    if on_retry is not None:
                        on_retry(attempt, e, d)
                    sleep(d)
            raise RetryError(attempts, last) from last

        return wrapper

    return deco
