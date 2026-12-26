"""The absorber on Pipecat 1.16's Flux sequence (VOZ-G0-08, spec B2 VOZ-AC-B2-12 reseat):
``ProposedUserStarted`` → interims on ``Update`` → [``EagerTranscriptionFrame``] → final on
``EndOfTurn`` → ``ProposedUserStopped`` (``flux/stt_base.py:846, :1025, :966, :936-945, :952``).
A socket that closes mid-turn ends it with an UNFINALIZED transcription and the same stop
proposal (``_end_turn_cut_short``, ``flux/stt_base.py:979-1001``)."""

import pytest
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState as E
from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)

from api.tests.turns import scenarios as S
from api.tests.turns.fakes import run_absorber
from api.tests.turns.flux_stub import FluxStub
from api.tests.turns.harness import Scenario, run_scenario
from api.tests.turns.test_absorber_unit import run_steps
from api.tests.turns.timeline import Timeline

PROPOSED = (ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame)


@pytest.mark.asyncio
async def test_proposed_frames_never_reach_the_aggregator():
    eager = EagerTranscriptionFrame("hola", "", "")
    out, _ = await run_absorber(
        [
            ProposedUserStartedSpeakingFrame(),
            InterimTranscriptionFrame("hola", "", ""),
            eager,
            ProposedUserStoppedSpeakingFrame(),
            TranscriptionFrame("hola", "", ""),
        ]
    )
    assert not [f for f in out if isinstance(f, PROPOSED)]
    # Tolerated, not acted on: hybrid runs with speculation off, so an eager transcript that
    # still arrives goes on untouched (the rewrite that counts it is VOZ-FASE-4).
    assert eager in out


@pytest.mark.asyncio
async def test_proposed_frames_dropped_also_while_muted():
    out, _ = await run_absorber([ProposedUserStartedSpeakingFrame()], user_muted=True)
    assert out == []


# B2 adversarial log #2 (CRITICAL): the local turn closes on the promoted interim and the bot
# answers; Flux keeps sending ``Update`` with the same words (in the silence before its
# ``EndOfTurn``, and once more after it). In hybrid the start strategy reads interims
# (``TranscriptionUserTurnStartStrategy(use_interim=True)``), so each repeat that reached the
# aggregator would open a turn and cut the bot.
def _late_update_scenario(id_: str, *late_texts: str) -> Scenario:
    """``late_texts`` arrive in order after the local close (bot talking), and again after the final."""
    return Scenario(
        id=id_,
        flux=[
            (0, "start", ""),
            (800, "update", S.TEXT),
            *[(2000 + 150 * i, "update", t) for i, t in enumerate(late_texts)],
            (2400, "end", S.TEXT),
            *[(2600 + 150 * i, "update", t) for i, t in enumerate(late_texts)],
        ],
        speaking=[(0, 1000)],
        verdicts=[E.COMPLETE],
        end_at=8000,
        bot_speaking_at=1300,
    )


# Flux's late ``Update`` may also rewrite the last word or drop one (Opus review G0 #2): with
# the local turn closed only an interim that adds words may reach the aggregator.
LATE_UPDATES = [
    _late_update_scenario("Srepeat", S.TEXT),
    _late_update_scenario("Srewritten", "quiero reservar para el domingo"),
    _late_update_scenario("Sshorter", "quiero reservar para el"),
    # Shorter, then the dropped word restored: still nothing beyond the longest text seen.
    _late_update_scenario("Sshorter_restored", "quiero reservar para el", S.TEXT),
]


def _interruptions_after_bot_started(r) -> int:
    keys = [key for _, key in r.events]
    first = keys.index("UP:BotStartedSpeakingFrame")
    return keys[first:].count("UP:InterruptionFrame")


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", LATE_UPDATES, ids=lambda sc: sc.id)
async def test_late_update_interim_after_local_close_opens_no_turn(scenario):
    r = await run_scenario(scenario, absorber=True)
    turns_opened = r.counts["UP:UserStartedSpeakingFrame"]
    assert turns_opened == 1, r.events
    assert _interruptions_after_bot_started(r) == 0, r.events
    assert [m[1].strip() for m in r.messages] == [S.TEXT]


@pytest.mark.asyncio
async def test_late_interim_with_new_words_still_reaches_the_aggregator():
    """The filter drops only what adds nothing: words beyond the mark are real speech."""
    scenario = _late_update_scenario("Sextended", S.TEXT + " por la tarde")
    r = await run_scenario(scenario, absorber=True)
    assert r.counts["UP:UserStartedSpeakingFrame"] == 2, r.events


# The shorter ``Update`` arrives while the local turn is still open (forwarded), and the word
# comes back after the close: the mark is the longest text seen, not the last one forwarded.
SHORTER_WHILE_OPEN = Scenario(
    id="Sshorter_while_open",
    flux=[
        (0, "start", ""),
        (700, "update", S.TEXT),
        (850, "update", "quiero reservar para el"),
        (2000, "update", S.TEXT),
        (2400, "end", S.TEXT),
        (2600, "update", S.TEXT),
    ],
    speaking=[(0, 1000)],
    verdicts=[E.COMPLETE],
    end_at=8000,
    bot_speaking_at=1300,
)


@pytest.mark.asyncio
async def test_mark_is_the_longest_text_not_the_last_forwarded():
    r = await run_scenario(SHORTER_WHILE_OPEN, absorber=True)
    keys = [key for _, key in r.events]
    closed = keys.index("UP:UserStoppedSpeakingFrame")
    # The restored word is not new: no interim reaches the aggregator after the close.
    # (The final's tail beyond the promoted text is the final path's business, not this filter's.)
    assert not [
        k for k in keys[closed:] if k.startswith("DOWN:InterimTranscriptionFrame")
    ], r.events


# Review r1 F2: the late filter is for interims after a local turn CLOSED. Before the local turn
# opens (production min_words: MinWords(3) alone, no VAD) a Flux revision must not freeze the
# interims that follow, or MinWords never sees 3 words and the barge-in waits for the final.
REVISION_BEFORE_OPEN = Scenario(
    id="Srevision_before_open",
    flux=[
        (100, "start", ""),
        (300, "update", "eh espera"),
        (500, "update", "espera un"),  # Flux revises the first word
        (700, "update", "espera un momento"),
        (900, "update", "espera un momento por"),
        (2500, "end", "espera un momento por favor"),
    ],
    speaking=[(100, 2300)],
    verdicts=[E.COMPLETE],
    end_at=9000,
    start="min_words_only",
    bot_speaking_at=0,
)


@pytest.mark.asyncio
async def test_revision_before_the_local_turn_opens_does_not_delay_the_barge_in():
    r = await run_scenario(REVISION_BEFORE_OPEN, absorber=True)
    interruptions = [
        t
        for t, key in r.events
        if key == "UP:InterruptionFrame" and t > REVISION_BEFORE_OPEN.bot_speaking_at
    ]
    assert interruptions and interruptions[0] < 1000, (interruptions, r.absorber_stats)


# Review r2 N2: after the local close the user goes on in the same Flux turn and Flux rewrites
# an earlier word while adding new ones. More tokens than the mark is new speech: it must reach
# the aggregator (production min_words) and barge in when it arrives, not at Flux's final.
CONT_REWRITE = Scenario(
    id="Scont_rewrite",
    flux=[
        (0, "start", ""),
        (800, "update", S.TEXT),
        (2300, "update", "quiero reservar para el domingo por la tarde"),
        (4000, "end", "quiero reservar para el domingo por la tarde"),
    ],
    speaking=[(0, 1000), (2100, 3600)],
    verdicts=[E.COMPLETE, E.COMPLETE],
    end_at=10500,
    start="min_words_only",
    bot_speaking_at=1300,
)


@pytest.mark.asyncio
async def test_a_late_rewrite_that_adds_words_barges_in_when_it_arrives():
    r = await run_scenario(CONT_REWRITE, absorber=True)
    keys = [key for _, key in r.events]
    bot = keys.index("UP:BotStartedSpeakingFrame")
    barge_ins = [t for t, key in r.events[bot:] if key == "UP:InterruptionFrame"]
    assert barge_ins and barge_ins[0] < 3000, (barge_ins, r.absorber_stats)


# The socket closes mid-turn (Pipecat 1.16): Flux never committed the text, so it is one more
# interim. No final will ever bring it, so what the turn still owes goes out with the discarded
# stop proposal, once and unfinalized: promoted into an open local turn, held without one.
CUT_TEXT = "hola buenas tardes"
LOCAL_TURN_OPENS = ("up", UserStartedSpeakingFrame)
LOCAL_VAD_STOPS = ("up", lambda: VADUserStoppedSpeakingFrame(stop_secs=0.2))


def _interim(text):
    return ("InterimTranscriptionFrame", text, None, "")


def _promoted(text):
    return ("PromotedTranscriptionFrame", text, False, "")


def _held(text):
    return ("HeldTranscriptionFrame", text, False, "")


async def _run_cut_short(first_words, local_turn, *after_cut):
    """StartOfTurn with ``first_words`` → ``local_turn`` → the socket closes → ``after_cut``."""
    steps = [
        ("stt", lambda stt: stt.emit_start_of_turn(first_words)),
        *local_turn,
        ("stt", lambda stt: stt.emit_cut_short(CUT_TEXT)),
        *after_cut,
    ]
    absorber, rec = await run_steps(
        [(to, step() if to == "up" else step) for to, step in steps],
        hold_ms=100,  # expires inside the run, after ``after_cut`` has started
        stt=FluxStub(Timeline()),
    )
    return absorber, rec.down


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_words, local_turn, expected",
    [
        pytest.param(
            "hola",
            [],
            [
                _interim("hola"),
                _interim(CUT_TEXT),
                _interim("quiero"),
                _held(CUT_TEXT),  # no local turn came for it within hold_ms
            ],
            id="no_local_turn",
        ),
        pytest.param(
            "hola",
            [LOCAL_TURN_OPENS],
            [
                _interim("hola"),
                _interim(CUT_TEXT),
                _promoted(CUT_TEXT),
                _interim("quiero"),
            ],
            id="local_turn_open",
        ),
        pytest.param(
            "hola buenas",
            [LOCAL_TURN_OPENS, LOCAL_VAD_STOPS],
            [
                _interim("hola buenas"),
                _promoted("hola buenas"),
                _interim(CUT_TEXT),
                _promoted("tardes"),
                _interim("quiero"),
            ],
            id="promoted_then_extended",
        ),
        pytest.param(
            "ola buena",
            [LOCAL_TURN_OPENS, LOCAL_VAD_STOPS],
            [
                _interim("ola buena"),
                _promoted("ola buena"),
                _interim(CUT_TEXT),
                ("TranscriptionReplaceFrame", CUT_TEXT, False, ""),
                _interim("quiero"),
            ],
            id="promoted_then_rewritten",
        ),
    ],
)
async def test_absorber_cut_short_unfinalized_text_is_never_emitted_as_final(
    first_words, local_turn, expected
):
    _, down = await _run_cut_short(
        first_words, local_turn, ("stt", lambda stt: stt.emit_start_of_turn("quiero"))
    )
    assert down == expected  # the whole output, frame by frame


@pytest.mark.asyncio
async def test_absorber_cut_short_proposed_stop_is_discarded():
    absorber, down = await _run_cut_short("hola", [LOCAL_TURN_OPENS], LOCAL_VAD_STOPS)
    # Not forwarded: it only lets the cut text out, and the local stop that comes later has
    # nothing left to promote.
    assert down == [_interim("hola"), _interim(CUT_TEXT), _promoted(CUT_TEXT)]
    assert absorber.stats["discarded_ProposedUserStoppedSpeakingFrame"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "local_turn, delivered",
    [
        pytest.param([LOCAL_TURN_OPENS], _promoted(CUT_TEXT), id="local_turn_open"),
        pytest.param([], _held(CUT_TEXT), id="held"),
    ],
)
async def test_interruption_after_a_cut_short_turn_does_not_reemit_its_interim(
    local_turn, delivered
):
    # Like after a final: the turn is over and its text goes out by itself, so its interim
    # would only open a local turn that nobody spoke.
    absorber, down = await _run_cut_short(
        "hola",
        local_turn,
        ("up", UserStoppedSpeakingFrame),
        ("up", InterruptionFrame),
        (0.15, None),
    )
    assert down == [_interim("hola"), _interim(CUT_TEXT), delivered]
    assert absorber.stats["reemitted_interim"] == 0


@pytest.mark.asyncio
async def test_absorber_cut_short_then_new_start_resets_turn_and_state():
    absorber, down = await _run_cut_short(
        "hola buenas",
        [LOCAL_TURN_OPENS, LOCAL_VAD_STOPS],
        ("stt", lambda stt: stt.emit_start_of_turn("hola buenas")),
        LOCAL_VAD_STOPS,
        ("stt", lambda stt: stt.emit_end_of_turn("hola buenas noches")),
    )
    # The caller starts over on the new connection. Diffed against the cut turn's words, the
    # repeated ones would be taken for text already delivered.
    assert down == [
        _interim("hola buenas"),
        _promoted("hola buenas"),
        _interim(CUT_TEXT),
        _promoted("tardes"),
        _interim("hola buenas"),
        _promoted("hola buenas"),
        ("TranscriptionFrame", "noches", True, ""),
    ]
    assert absorber.stats["turn_closed_without_final"] == 1
    assert absorber.stats["finals_received"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before_the_local_turn",
    [
        pytest.param([], id="released_into_the_turn"),
        pytest.param([(0.15, None)], id="hold_expired"),
    ],
)
async def test_absorber_cut_short_held_tail_is_not_repeated_by_the_next_local_stop(
    before_the_local_turn,
):
    _, down = await _run_cut_short(
        "hola buenas",
        [LOCAL_TURN_OPENS, LOCAL_VAD_STOPS, ("up", UserStoppedSpeakingFrame)],
        *before_the_local_turn,
        LOCAL_TURN_OPENS,
        LOCAL_VAD_STOPS,
    )
    assert down == [
        _interim("hola buenas"),
        _promoted("hola buenas"),
        _interim(CUT_TEXT),
        _held("tardes"),
    ]
