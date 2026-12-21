"""A worker forked while the sun cache lock is held can still use the cache."""

import pytest

from breos import _sun_cache


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs fork")
def test_a_worker_forked_while_the_lock_is_held_can_use_the_cache():
    import multiprocessing

    context = multiprocessing.get_context("fork")
    with _sun_cache._LOCK:
        worker = context.Process(target=_sun_cache.clear)
        worker.start()
    worker.join(timeout=30)
    if worker.is_alive():
        worker.kill()
        worker.join()
    assert worker.exitcode == 0
