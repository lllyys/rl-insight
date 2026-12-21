# Copyright (c) 2026 verl-project authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""UTF-8 byte-budget enforcement for JSON and summary outputs (B4)."""

from __future__ import annotations

import json
from typing import Any

DEFAULT_MAX_RESPONSE_BYTES = 32 * 1024  # 32 KiB


def encode_json_bytes(obj: Any) -> bytes:
    """Serialize *obj* to compact UTF-8 JSON bytes."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _stamp_response_bytes(payload: dict[str, Any]) -> int:
    """Set ``payload['response_bytes']`` so it equals the exact UTF-8 JSON byte length."""
    payload["response_bytes"] = 0
    size = len(encode_json_bytes(payload))
    for _ in range(4):
        payload["response_bytes"] = size
        new_size = len(encode_json_bytes(payload))
        if new_size == size:
            return size
        size = new_size
    payload["response_bytes"] = size
    return len(encode_json_bytes(payload))


def _mark_budget_truncated(payload: dict[str, Any]) -> None:
    payload["truncated"] = True
    reasons = payload.setdefault("truncation_reasons", [])
    if isinstance(reasons, list) and "response_bytes_budget" not in reasons:
        reasons.append("response_bytes_budget")


def _sync_returned_count(payload: dict[str, Any], list_key: str) -> None:
    items = payload.get(list_key)
    if not isinstance(items, list):
        return
    returned_key = f"returned_{list_key}"
    if returned_key in payload:
        payload[returned_key] = len(items)


def enforce_json_budget(
    payload: dict[str, Any],
    *,
    list_key: str | None = None,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> dict[str, Any]:
    """Enforce a hard UTF-8 byte budget on a JSON response dict.

    Guarantees:
    - ``len(encode_json_bytes(result)) <= max_bytes``
    - ``result["response_bytes"] == len(encode_json_bytes(result))``
    - Valid parseable JSON with ``truncated=True`` and ``"response_bytes_budget"``
      in ``truncation_reasons`` whenever trimming occurs.
    """
    budget = int(max_bytes)
    if budget <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes!r}")
    if _stamp_response_bytes(payload) <= budget:
        return payload

    _mark_budget_truncated(payload)

    # 1) Binary-search shrink the primary list field if present.
    if list_key and isinstance(payload.get(list_key), list):
        original = list(payload[list_key])
        lo, hi = 0, len(original)
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            payload[list_key] = original[:mid]
            _sync_returned_count(payload, list_key)
            if _stamp_response_bytes(payload) <= budget:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        payload[list_key] = original[:best]
        _sync_returned_count(payload, list_key)
        if _stamp_response_bytes(payload) <= budget:
            return payload

    # 2) Trim secondary large fields (lanes, warnings, etc.) if still over budget.
    for secondary_key in ("lanes", "warnings", "series", "metrics", "traces", "spans", "experiments"):
        if secondary_key == list_key:
            continue
        if isinstance(payload.get(secondary_key), list) and payload[secondary_key]:
            payload[secondary_key] = []
            _sync_returned_count(payload, secondary_key)
            if _stamp_response_bytes(payload) <= budget:
                return payload

    # 3) Last resort: minimal valid envelope; reject if budget cannot fit it.
    minimal: dict[str, Any] = {
        "truncated": True,
        "truncation_reasons": ["response_bytes_budget"],
    }
    if list_key:
        minimal[list_key] = []
    min_size = _stamp_response_bytes(minimal)
    if min_size > budget:
        raise ValueError(
            f"max_response_bytes={budget} is too small for minimal valid JSON response "
            f"({min_size} bytes required)."
        )
    return minimal


def truncate_utf8_text(
    text: str,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    *,
    suffix: str = "\n...[truncated]",
) -> tuple[str, bool]:
    """Truncate *text* to <= *max_bytes* UTF-8 bytes without splitting multi-byte chars."""
    budget = int(max_bytes)
    if budget <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes!r}")
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text, False

    suffix_bytes = suffix.encode("utf-8")
    if len(suffix_bytes) >= budget:
        # Extreme tiny budget: safely slice suffix itself at UTF-8 char boundary.
        cut = suffix_bytes[:budget]
        return cut.decode("utf-8", errors="ignore"), True

    allowed = budget - len(suffix_bytes)
    prefix = raw[:allowed].decode("utf-8", errors="ignore")
    result = prefix + suffix
    # Verify invariant strictly
    while len(result.encode("utf-8")) > budget and prefix:
        prefix = prefix[:-1]
        result = prefix + suffix
    return result, True
