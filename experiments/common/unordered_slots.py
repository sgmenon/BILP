"""Small exact assignment solver for permutation-invariant output slots."""

from __future__ import annotations

from functools import lru_cache

from torch import Tensor


def minimum_cost_assignment(cost: Tensor) -> tuple[int, ...]:
    """Assign each row to a distinct column with minimum total cost."""
    if cost.ndim != 2:
        raise ValueError("Assignment cost must be a matrix")
    object_count, slot_count = cost.shape
    if object_count > slot_count:
        raise ValueError("Need at least as many slots as objects")
    values = cost.detach().cpu().tolist()

    @lru_cache(maxsize=None)
    def solve(object_index: int, used_mask: int) -> tuple[float, tuple[int, ...]]:
        if object_index == object_count:
            return 0.0, ()
        best_cost = float("inf")
        best_slots: tuple[int, ...] = ()
        for slot in range(slot_count):
            if used_mask & (1 << slot):
                continue
            remaining_cost, remaining_slots = solve(
                object_index + 1,
                used_mask | (1 << slot),
            )
            candidate = values[object_index][slot] + remaining_cost
            if candidate < best_cost:
                best_cost = candidate
                best_slots = (slot, *remaining_slots)
        return best_cost, best_slots

    return solve(0, 0)[1]
