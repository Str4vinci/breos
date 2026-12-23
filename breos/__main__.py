"""The ``breos`` command and ``python -m breos``."""

from __future__ import annotations

import gc


def main() -> int:
    """Load the command line with the garbage collector paused, then run it.

    A run's libraries create a few hundred thousand objects that live until the
    process ends. Pausing the collector while they load and then freezing them
    spares a short run a quarter of its time. The command owns its process, so
    nothing else is affected; the library itself never freezes objects.
    """
    gc.disable()
    try:
        from breos import cli
    finally:
        gc.freeze()
        # Few of a run's objects are garbage cycles: look for them less often
        # than after every 700 new objects.
        gc.set_threshold(5000, 10, 10)
        gc.enable()
    return cli.main()


if __name__ == "__main__":
    raise SystemExit(main())
