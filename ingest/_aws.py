"""Retry and error handling shared by the ingestion jobs that call AWS."""

from __future__ import annotations

import random
import sys
import time
from collections.abc import Callable
from typing import NoReturn, TypeVar

from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)

T = TypeVar("T")

# botocore retries throttled calls on its own, with backoff. That hides the
# throttle and stretches every timing, so these jobs pace themselves and retry
# explicitly instead.
#
# connect_timeout also bounds sending the request body: urllib3 keeps the
# connect timeout on the socket until the request is sent, and Python's
# sendall treats a socket timeout as the limit for the whole send. A 6.7 MiB
# PutVectors body over a slow uplink overran a 10-second value on 15/11.
# 60 s is botocore's own default; batch sizes are kept small as well.
NO_SDK_RETRIES = Config(
    retries={"mode": "standard", "total_max_attempts": 1},
    connect_timeout=60,
    read_timeout=120,
)

RETRYABLE = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ModelNotReadyException",
        "InternalServerException",
    }
)

# Network failures before a response arrives. Retrying is safe for both jobs:
# an embedding request has no side effect, and PutVectors overwrites by key.
NETWORK_ERRORS = (
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)


def call_with_backoff(
    fn: Callable[[], T],
    *,
    attempts: int = 6,
    base: float = 2.0,
    cap: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
    log: Callable[[str], None] = print,
) -> T:
    """Call fn, retrying throttling, transient service errors and network failures."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except ClientError as error:
            code = error.response["Error"]["Code"]
            if code not in RETRYABLE or attempt == attempts:
                raise
            reason = code
        except NETWORK_ERRORS as error:
            if attempt == attempts:
                raise
            reason = type(error).__name__
        delay = min(cap, base * 2 ** (attempt - 1)) * (0.5 + rng() / 2)
        log(f"  {reason}: retry {attempt} of {attempts - 1} in {delay:.1f} s")
        sleep(delay)
    raise AssertionError("unreachable")


def exit_on_client_error(error: ClientError, hints: dict[str, str] | None = None) -> NoReturn:
    code = error.response["Error"]["Code"]
    message = error.response["Error"]["Message"]
    hint = (hints or {}).get(code, "")
    sys.exit(f"{code}: {message}\n\n{hint}".rstrip())


def exit_on_network_error(error: Exception, what: str) -> NoReturn:
    sys.exit(f"{type(error).__name__}: {error}\n\nThe network failed after every retry. {what}")
