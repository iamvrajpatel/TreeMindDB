"""Provider-neutral records for model token usage."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ApiTokenUsage:
    provider: str
    request_type: str
    category: str
    operation: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
