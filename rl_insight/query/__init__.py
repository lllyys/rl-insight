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

"""Stdlib-only read-only query core for RL-Insight."""

from .budget import DEFAULT_MAX_RESPONSE_BYTES, encode_json_bytes, enforce_json_budget, truncate_utf8_text
from .client import (
    MAX_UPSTREAM_RESPONSE_BYTES,
    PrometheusReadOnlyClient,
    ReadOnlyBackendError,
    TempoReadOnlyClient,
    is_loopback_host,
    validate_base_url,
)
from .core import QueryClient, aggregate_lane_intervals
from .formatters import format_summary

__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "MAX_UPSTREAM_RESPONSE_BYTES",
    "PrometheusReadOnlyClient",
    "QueryClient",
    "ReadOnlyBackendError",
    "TempoReadOnlyClient",
    "aggregate_lane_intervals",
    "encode_json_bytes",
    "enforce_json_budget",
    "format_summary",
    "is_loopback_host",
    "truncate_utf8_text",
    "validate_base_url",
]
