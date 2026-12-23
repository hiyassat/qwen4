from __future__ import annotations

from app.config import settings


def output_tokens_for_criteria(criteria_count: int) -> int:
    """Scale max_new_tokens so large criteria matrices don't truncate JSON."""
    count = max(0, criteria_count)
    base = settings.evaluator_max_new_tokens
    per_item = settings.evaluator_tokens_per_criterion
    cap = settings.evaluator_max_new_tokens_cap
    return min(base + count * per_item, cap)


def criteria_batch_size() -> int:
    return max(5, settings.evaluator_criteria_batch_size)
