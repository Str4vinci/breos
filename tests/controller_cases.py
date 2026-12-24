"""Runs App's static instructions through the civil-day controller, the reference for the static path."""

from breos.smart_charging import FixedTargetDayController


def drive_the_daily_controller(monkeypatch):
    """Send App's next fixed instructions through :class:`FixedTargetDayController` instead of the static path."""
    import breos.runners.app as runner

    run_projection = runner.run_projection

    def controlled(*args, **kwargs):
        if kwargs.get("day_controller") is None and kwargs.get("instructions") is not None:
            kwargs = {
                **kwargs,
                "day_controller": FixedTargetDayController(kwargs["instructions"]),
                "instructions": None,
            }
        return run_projection(*args, **kwargs)

    monkeypatch.setattr(runner, "run_projection", controlled)
