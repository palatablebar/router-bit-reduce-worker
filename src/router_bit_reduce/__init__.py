"""Deterministic CNC router-bit timber species alignment and shard reduction package."""

from .engine import DEFAULT_RULE, RouterBitAlignmentEngine
from .http_api import ROUTE_TABLE, ToolingApiRouter, create_http_server

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_RULE",
    "ROUTE_TABLE",
    "RouterBitAlignmentEngine",
    "ToolingApiRouter",
    "__version__",
    "create_http_server",
]
