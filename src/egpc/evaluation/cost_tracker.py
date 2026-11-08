"""End-to-end cost accounting. For a self-hosted executor, cost = GPU wall-clock x hourly rate."""

from __future__ import annotations


def gpu_cost_usd(wall_clock_s: float, gpu_hourly_usd: float) -> float:
    return wall_clock_s / 3600.0 * gpu_hourly_usd
