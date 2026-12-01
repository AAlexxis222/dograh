"""TEMPORARY trial plugin (ci/audit): reorder the collected tests with a seed, to look for
order dependence. Modules are shuffled, then the tests inside each module, like
pytest-randomly does. Every xdist worker sees the same seed, so they agree on the order.
Loaded with `-p api.tests._trial_shuffle`; active only when TEST_SHUFFLE_SEED is set."""

import os
import random


def pytest_collection_modifyitems(config, items):
    seed = os.environ.get("TEST_SHUFFLE_SEED")
    if not seed:
        return
    rng = random.Random(seed)
    modules: dict[str, list] = {}
    for item in items:
        modules.setdefault(item.nodeid.split("::")[0], []).append(item)
    groups = list(modules.values())
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
    items[:] = [item for group in groups for item in group]
