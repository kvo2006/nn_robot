"""Data layer: transport, MOEX ISS, T-Invest REST (all read-only)."""
from __future__ import annotations

from nn_robot.data.transport import (
    DEFAULT_TINKOFF_LIMITS,
    PROJECT_ROOT,
    DataError,
    PermanentError,
    RateLimiter,
    RateLimits,
    TransientError,
    load_ca_bundle,
    make_ssl_context,
    merged_section,
    repo_git_sha,
    retry_call,
    sha256_file,
    write_manifest,
)
from nn_robot.data.moex_iss import MoexIssClient
from nn_robot.data.tinkoff_rest import TinkoffRestClient

__version__ = "0.1.0"

__all__ = [
    "PROJECT_ROOT",
    "DataError",
    "TransientError",
    "PermanentError",
    "RateLimiter",
    "RateLimits",
    "DEFAULT_TINKOFF_LIMITS",
    "load_ca_bundle",
    "make_ssl_context",
    "repo_git_sha",
    "sha256_file",
    "write_manifest",
    "retry_call",
    "merged_section",
    "MoexIssClient",
    "TinkoffRestClient",
]
