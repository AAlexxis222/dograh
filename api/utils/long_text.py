"""The start of a long text somebody else wrote: how much of it is read, and what may be written from it."""

from collections.abc import Callable

# How much of a text somebody else wrote the log and failure patterns read. They run on the event loop every call
# shares, and even a linear pattern takes about a second per million characters.
SHORT_CUT = 16_384
LONG_CUT = 24_576
_CUT_MARK = " [cut]"


def _common_start(first: str, second: str) -> str:
    """The longest beginning two texts share, found by halving slices (character by character is far slower)."""
    low, high = 0, min(len(first), len(second))
    while low < high:
        middle = (low + high + 1) // 2
        if first[low:middle] == second[low:middle]:
            low = middle
        else:
            high = middle - 1
    return first[:low]


def apply_to_start(rules: Callable[[str], str], text: str) -> str:
    """``rules(text)``; for a text over LONG_CUT characters, what the rules make of its start, and a mark.

    A cut can split a secret, and no pattern recognises half of one. So the rules run on two beginnings of the
    text and only what both results share is written: where one cut splits a secret, the other result differs.
    Known limit: a secret longer than LONG_CUT - SHORT_CUT that both cuts split can show its beginning.
    """
    if len(text) <= LONG_CUT:
        return rules(text)
    return _common_start(rules(text[:SHORT_CUT]), rules(text[:LONG_CUT])) + _CUT_MARK
