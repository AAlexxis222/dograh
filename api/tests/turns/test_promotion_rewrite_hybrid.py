"""Flux rewrites, inside one open local turn, words the absorber already promoted at an earlier
pause: over the real aggregator, the model reads the corrected sentence once."""

import asyncio

import pytest

from api.tests.turns.test_cut_short_hybrid import (
    _cut,
    _cut_while_speaking,
    _pause,
    _speak,
)
from api.tests.turns.test_opening_gate_hybrid import FIRST, Opening

HEARD, CORRECTED = "quero una meza", "quiero una mesa para dos"


async def _goes_on(call: Opening, update: str, pause: float = 0.1) -> None:
    """The caller speaks again after a pause, Flux updates the same turn, and they pause."""
    await call.audio(voice=True)
    await asyncio.sleep(0.05)
    await call.stt.emit_update(update)
    await asyncio.sleep(0.05)
    await _pause(call, pause)


async def _promoted_then_corrected(call: Opening) -> None:
    await _speak(call, "quero", HEARD)
    await _pause(call)
    await _goes_on(call, CORRECTED)


async def the_final_repeats_it(call: Opening) -> None:
    await _promoted_then_corrected(call)
    await call.stt.emit_end_of_turn("Quiero una mesa para dos.")


async def the_final_extends_it(call: Opening) -> None:
    await _promoted_then_corrected(call)
    await call.stt.emit_end_of_turn(f"{CORRECTED} personas")


async def the_final_rewrites_it_again(call: Opening) -> None:
    await _promoted_then_corrected(call)
    await call.stt.emit_end_of_turn("quisiera una mesa para dos")


async def corrected_then_extended_then_corrected(call: Opening) -> None:
    await _promoted_then_corrected(call)
    await _goes_on(call, f"{CORRECTED} persona")
    await _goes_on(call, f"{CORRECTED} personas hoy")
    await call.stt.emit_end_of_turn(f"{CORRECTED} personas hoy")


async def the_socket_closes_after_it(call: Opening) -> None:
    await _promoted_then_corrected(call)
    await _cut(call, f"{CORRECTED} personas")


async def after_the_words_of_an_earlier_turn(call: Opening) -> None:
    await _cut_while_speaking(call)
    await _promoted_then_corrected(call)
    await call.stt.emit_end_of_turn(f"{CORRECTED} personas")


async def the_second_promotion_only_extends(call: Opening) -> None:
    await _speak(call, "quiero", "quiero una mesa")
    await _pause(call)
    await _goes_on(call, CORRECTED)
    await call.stt.emit_end_of_turn(CORRECTED)


async def the_local_turn_closed_in_between(call: Opening) -> None:
    await _speak(call, "quero", HEARD)
    await _pause(call, 1.0)
    await _goes_on(call, CORRECTED)
    await call.stt.emit_end_of_turn(CORRECTED)


# What the caller does, the texts the aggregator takes, the messages of the model.
ROWS = [
    (the_final_repeats_it, [HEARD, CORRECTED], [CORRECTED]),
    (
        the_final_extends_it,
        [HEARD, CORRECTED, "personas"],
        [f"{CORRECTED} personas"],
    ),
    (
        the_final_rewrites_it_again,
        [HEARD, CORRECTED, "quisiera una mesa para dos"],
        ["quisiera una mesa para dos"],
    ),
    (
        corrected_then_extended_then_corrected,
        [HEARD, CORRECTED, "persona", f"{CORRECTED} personas hoy"],
        [f"{CORRECTED} personas hoy"],
    ),
    (
        the_socket_closes_after_it,
        [HEARD, CORRECTED, "personas"],
        [f"{CORRECTED} personas"],
    ),
    (
        after_the_words_of_an_earlier_turn,
        [FIRST, HEARD, CORRECTED, "personas"],
        [f"{FIRST} {CORRECTED} personas"],
    ),
    (
        the_second_promotion_only_extends,  # the delta, not a replace
        ["quiero una mesa", "para dos"],
        [CORRECTED],
    ),
    (
        the_local_turn_closed_in_between,  # nothing pending to replace: a new message
        [HEARD, CORRECTED],
        [HEARD, CORRECTED],
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "script, aggregated, messages", ROWS, ids=[row[0].__name__ for row in ROWS]
)
async def test_a_corrected_promotion_reaches_the_model_once(
    script, aggregated, messages
):
    call = Opening()

    async def drive(call: Opening):
        await call.gate.release()
        await script(call)
        await asyncio.sleep(1.5)

    await call.run(drive)
    assert [text for text, _final in call.aggregated] == aggregated
    assert call.messages == messages
