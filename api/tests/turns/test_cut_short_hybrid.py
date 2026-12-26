"""The STT's socket closes mid-turn (Pipecat 1.16) on a hybrid call, over the real aggregator
and the opening gate: every word the caller said reaches the model once, the text the STT never
committed never does as a final, and its stop proposal closes no turn (VOZ-SYNC-34)."""

import asyncio

import pytest

from api.tests.turns.test_opening_gate_hybrid import FIRST, SECOND, Opening

BOTH = f"{FIRST} {SECOND}"


async def _speak(call: Opening, first_words: str, update: str = "") -> None:
    """The caller starts a sentence and is still at it."""
    await call.stt.emit_start_of_turn(first_words)
    await call.audio(voice=True)
    await asyncio.sleep(0.05)
    await call.stt.emit_update(update)
    await asyncio.sleep(0.05)


async def _pause(call: Opening, seconds: float = 0.1) -> None:
    await call.audio(voice=False)
    await asyncio.sleep(seconds)


async def _cut(call: Opening, text: str) -> None:
    await call.stt.emit_cut_short(text)
    await asyncio.sleep(0.1)


async def _cut_while_speaking(call: Opening) -> None:
    await call.gate.release()
    await _speak(call, "hola", FIRST)
    await _cut(call, FIRST)


async def keeps_talking(call: Opening) -> None:
    await _cut_while_speaking(call)
    await call.say(SECOND)


async def pauses_after_the_cut(call: Opening) -> None:
    await _cut_while_speaking(call)
    await _pause(call)


async def words_after_the_local_stop(call: Opening) -> None:
    await call.gate.release()
    await _speak(call, "hola")
    await _pause(call)
    await call.stt.emit_update(FIRST)
    await _cut(call, FIRST)


async def retained_then_second_sentence(call: Opening) -> None:
    await _speak(call, "hola", FIRST)
    await _pause(call)
    await _cut(call, FIRST)
    await call.say(SECOND)
    await call.gate.release()


async def retained_and_nothing_else(call: Opening) -> None:
    await _speak(call, "hola", FIRST)
    await _pause(call)
    await _cut(call, FIRST)
    await call.gate.release()


async def promoted_then_extended(call: Opening) -> None:
    await call.gate.release()
    await _speak(call, "hola", "hola buenas")
    await _pause(call)
    await call.audio(voice=True)
    await call.stt.emit_update(FIRST)
    await _cut(call, FIRST)
    await call.say(SECOND)


async def promoted_then_rewritten(call: Opening) -> None:
    await call.gate.release()
    await _speak(call, "ola", "ola buena")
    await _pause(call)
    await call.audio(voice=True)
    await call.stt.emit_update(FIRST)
    await _cut(call, FIRST)
    await call.say(SECOND)


async def promoted_in_a_closed_turn_then_extended(call: Opening) -> None:
    await call.gate.release()
    await _speak(call, "hola", "hola buenas")
    await _pause(call, 1.0)  # the local turn closes
    await _cut(call, FIRST)


async def everything_already_delivered(call: Opening) -> None:
    await call.gate.release()
    await _speak(call, "hola", FIRST)
    await _pause(call, 1.0)
    await _cut(call, FIRST)


async def two_cuts(call: Opening) -> None:
    await _cut_while_speaking(call)
    await _speak(call, "quiero", SECOND)
    await _cut(call, SECOND)
    await _pause(call)


async def two_cuts_retained(call: Opening) -> None:
    await _speak(call, "hola", FIRST)
    await _cut(call, FIRST)
    await _speak(call, "quiero", SECOND)
    await _pause(call)
    await _cut(call, SECOND)
    await call.gate.release()


async def no_text_yet(call: Opening) -> None:
    await call.gate.release()
    await _speak(call, "")
    await _cut(call, "")
    await call.say(SECOND)


async def blank_text(call: Opening) -> None:
    await _speak(call, "")
    await _cut(call, "  ")
    await call.gate.release()
    await call.say(SECOND)


async def same_words_again_in_a_new_turn(call: Opening) -> None:
    # Audio the STT already had is not sent to the new connection, so a new turn with the
    # same words is the caller saying them again.
    await _cut_while_speaking(call)
    await call.say(FIRST)


async def same_words_again_in_the_same_turn(call: Opening) -> None:
    await _cut_while_speaking(call)
    await _pause(call)
    await call.stt.emit_end_of_turn(FIRST)


async def _sentence_flux_rewrites(call: Opening) -> None:
    """A second sentence in the same local turn, promoted at a pause and then corrected."""
    await _speak(call, "quero", "quero una meza")
    await _pause(call)
    await call.audio(voice=True)
    await asyncio.sleep(0.05)
    await call.stt.emit_end_of_turn("quiero una mesa")
    await _pause(call)


async def cut_then_the_next_turn_is_rewritten(call: Opening) -> None:
    await _cut_while_speaking(call)
    await _sentence_flux_rewrites(call)


async def final_then_the_next_turn_is_rewritten(call: Opening) -> None:
    await call.gate.release()
    await _speak(call, "hola", FIRST)
    await call.stt.emit_end_of_turn(FIRST)
    await asyncio.sleep(0.05)
    await _sentence_flux_rewrites(call)


# What the caller does, the texts the aggregator takes (final?), the messages of the model.
ROWS = [
    (keeps_talking, [(FIRST, False), (SECOND, True)], [BOTH]),
    (pauses_after_the_cut, [(FIRST, False)], [FIRST]),
    (
        words_after_the_local_stop,
        [("hola", False), ("buenas tardes", False)],
        [FIRST],
    ),
    (retained_then_second_sentence, [(FIRST, False), (SECOND, True)], [BOTH]),
    (retained_and_nothing_else, [(FIRST, False)], [FIRST]),
    (
        promoted_then_extended,
        [("hola buenas", False), ("tardes", False), (SECOND, True)],
        [BOTH],
    ),
    (
        promoted_then_rewritten,  # the replace takes the promoted text away
        [("ola buena", False), (FIRST, False), (SECOND, True)],
        [BOTH],
    ),
    (
        promoted_in_a_closed_turn_then_extended,
        [("hola buenas", False), ("tardes", False)],
        ["hola buenas", "tardes"],
    ),
    (everything_already_delivered, [(FIRST, False)], [FIRST]),
    (two_cuts, [(FIRST, False), (SECOND, False)], [BOTH]),
    (two_cuts_retained, [(FIRST, False), (SECOND, False)], [BOTH]),
    (no_text_yet, [(SECOND, True)], [SECOND]),
    (blank_text, [(SECOND, True)], [SECOND]),
    (
        same_words_again_in_a_new_turn,
        [(FIRST, False), (FIRST, True)],
        [f"{FIRST} {FIRST}"],
    ),
    (same_words_again_in_the_same_turn, [(FIRST, False)], [FIRST]),
    (
        cut_then_the_next_turn_is_rewritten,  # the replace takes only its own turn's text
        [(FIRST, False), ("quero una meza", False), ("quiero una mesa", True)],
        [f"{FIRST} quiero una mesa"],
    ),
    (
        final_then_the_next_turn_is_rewritten,
        [(FIRST, True), ("quero una meza", False), ("quiero una mesa", True)],
        [f"{FIRST} quiero una mesa"],
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "script, aggregated, messages", ROWS, ids=[row[0].__name__ for row in ROWS]
)
async def test_cut_short_words_reach_the_model_once_and_never_as_final(
    script, aggregated, messages
):
    call = Opening()

    async def drive(call: Opening):
        await script(call)
        await asyncio.sleep(1.5)

    await call.run(drive)
    assert call.aggregated == aggregated
    assert call.messages == messages
