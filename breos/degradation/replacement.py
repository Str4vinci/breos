"""Horizon guards shared by stationary and vehicle pack replacement."""


def replacement_skip_reason(
    *,
    allow_terminal_replacement: bool,
    final_period: bool,
    remaining_steps: int,
    min_remaining_steps: float,
) -> str | None:
    """Name the first rule that skips a swap at a period close, or allow it with None.

    A pack bought with less than the minimum left to serve is not bought.
    The period closing on the span's last step is its final one, whole or
    partial; a pack bought there would serve no step. Any positive minimum
    skips that period too, so it is named first.
    """
    if remaining_steps < min_remaining_steps:
        return "min_remaining_years"
    if final_period and not allow_terminal_replacement:
        return "terminal_period"
    return None
