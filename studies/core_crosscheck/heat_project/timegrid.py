"""Partition a duration into fixed steps and at most one shortened step."""

import math


def split_time(dt, final_time):
    """Return the number of full steps and a remaining step, if any."""
    count = math.floor(final_time / dt)
    remaining = final_time - count * dt
    rounding = min(8 * math.ulp(final_time), dt / 4)
    if remaining >= dt - rounding:
        return count + 1, 0.0
    if count and remaining <= rounding:
        return count, 0.0
    return count, remaining
