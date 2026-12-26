"""``TurnSignalAbsorberProcessor`` — the hybrid turn mode (spec §6.1.1, ratified form F1).

Sits at point B, right above the user aggregator (below the answer supervisor, which reads
the raw proposals), when ``turn.source=local`` runs over a server-turn STT (Deepgram Flux,
Dograh-Flux, Cartesia ink-2). The STT transcribes; the local VAD + analyzer decide the turns:

* The STT's own turn proposals (Pipecat 1.12 ``ProposedUserStarted/StoppedSpeakingFrame``,
  Flux's StartOfTurn/EndOfTurn) are discarded, under mute too, so they never reach the
  aggregator's turn controller: one that did would leave ``_user_speaking`` set and keep the
  local close from finalizing.
* An interim is forwarded only with a local turn open or when it adds words: Flux repeats the
  same text in its ``Update`` interims, and with the local turn closed a repeat would open a
  new turn (the start strategy reads interims) and cut the bot.
* On the local VAD stop, with a local turn open, the last interim is *promoted* as a
  ``TranscriptionFrame(finalized=False)`` so the local stop strategy has text to close on.
  A second promotion of the same Flux turn sends only the token delta, or a
  ``TranscriptionReplaceFrame`` when Flux rewrote what the first one carried (D-11).
* Flux's final then takes one of four branches: extends what was promoted → the token
  delta; rewrites it → ``TranscriptionReplaceFrame`` (D-11); arrives with no local turn open
  after text went out → the tail is delivered as a message of its own (D-12); arrives with
  nothing emitted and no local turn open → held ``hold_ms`` for the next local turn, then
  delivered as a message of its own (D-13). A *second* final of the same Flux turn never
  replaces: what it does not extend is appended as a message of its own.
* Text the STT never committed (Pipecat 1.16: the socket closes mid-turn and the turn so far
  arrives with ``finalized=False``) is not a final: it is handled as one more interim. No
  final will follow, so what the turn still owes goes out with the discarded stop proposal,
  unfinalized: promoted (or replaced) into an open local turn, held without one.
* State is indexed by Flux turn and reset on Flux's *next* StartOfTurn proposal, never on its
  stop proposal (in 1.7 the stop overtook its own final, spike 8a S10; in 1.12 it is a
  ControlFrame that follows the final, and a second final may still extend the turn).

Measured in the 8a spike (``docs/2026-09-09-8a-hybrid-turn-viability`` in the XPAND voice
repo): without this processor the aggregator sees two sets of turn signals and, with a
pause mid-sentence, either loses the tail or opens a ghost turn.
"""

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from itertools import count

from loguru import logger

from api.schemas.turn_configuration import (
    DEFAULT_HYBRID_HOLD_MS,
    DEFAULT_HYBRID_WAIT_MS,
)
from api.services.pipecat.turns.frames import (
    HeldTranscriptionFrame,
    PromotedTranscriptionFrame,
    TranscriptionReplaceFrame,
)
from api.services.pipecat.turns.text_delta import token_count, token_delta
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.time import time_now_iso8601


@dataclass
class FluxTurn:
    # Names the turn on its frames, so that a replace takes away only its own text.
    number: int = field(default_factory=count().__next__, init=False)
    last_interim: str | None = None
    # Longest interim text of this Flux turn, the reference a late interim must extend.
    high_water: str | None = None
    # A local turn closed while this Flux turn was live: from then on interims are late.
    local_closed: bool = False
    emitted: str | None = None  # text already sent downstream for this Flux turn
    final_seen: bool = False
    stop_seen: bool = False  # Flux's stop proposal seen before any final
    # The turn's text when the socket closed mid-turn.
    cut_short: TranscriptionFrame | None = field(default=None, repr=False)
    # What ``emitted`` becomes once the held frame leaves (a held tail is not the whole text).
    held_text: str | None = None
    interim_frame: InterimTranscriptionFrame | None = field(default=None, repr=False)


class TurnSignalAbsorberProcessor(FrameProcessor):
    def __init__(
        self,
        *,
        wait_ms: int = DEFAULT_HYBRID_WAIT_MS,
        hold_ms: int = DEFAULT_HYBRID_HOLD_MS,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._wait_s = wait_ms / 1000.0
        self._hold_s = hold_ms / 1000.0
        self._turn: FluxTurn | None = None
        self._local_open = False
        self._muted = False
        self._wait_task: asyncio.Task | None = None
        # The Flux turn is kept with the held final: only finals of that same turn
        # carry its text, so only they may supersede it.
        self._held: tuple[HeldTranscriptionFrame, asyncio.Task, FluxTurn] | None = None
        self.stats: Counter = Counter()

    # ---- helpers -------------------------------------------------------
    def _turn_or_new(self) -> FluxTurn:
        if self._turn is None:
            self._turn = FluxTurn()
        return self._turn

    async def _cancel_wait(self) -> None:
        if self._wait_task is not None:
            await self.cancel_task(self._wait_task)
            self._wait_task = None

    async def _forward(self, frame: Frame, direction: FrameDirection) -> None:
        """Single exit for transcripts toward the aggregator (counted once each)."""
        self.stats["forwarded"] += 1
        await self.push_frame(frame, direction)

    async def _promote(self) -> None:
        turn = self._turn
        # ``.strip()``: an interim of pure whitespace is text to nobody. Promoting it
        # would push a blank transcription into the aggregation and leave ``emitted``
        # holding whitespace, which the next final would then diff against.
        if (
            turn is None
            or turn.final_seen
            or self._muted
            or not (turn.last_interim or "").strip()
        ):
            return
        text = turn.last_interim
        frame_type, payload = PromotedTranscriptionFrame, text
        if turn.emitted is not None:
            delta = token_delta(turn.emitted, text)
            if delta == "":
                return
            if delta is None:
                # D-11: what this corrects may still be pending in the open local turn. The
                # replace takes away only what is: after a local close it just appends.
                self.stats["promoted_rewrite"] += 1
                frame_type = TranscriptionReplaceFrame
            else:
                payload = delta
        src = turn.interim_frame
        await self._forward(
            frame_type(
                payload,
                src.user_id if src else "",
                time_now_iso8601(),
                finalized=False,
                stt_turn=turn.number,
            ),
            FrameDirection.DOWNSTREAM,
        )
        # Only after the push: a final arriving inside the push must not see ``emitted``
        # set for text that never left (spike red team §7).
        turn.emitted = text
        self.stats["promoted"] += 1

    async def _wait_then_promote(self) -> None:
        await asyncio.sleep(self._wait_s)
        self.stats["wait_expired"] += 1
        await self._promote()

    async def _on_local_vad_stop(self) -> None:
        # Promote only with a local turn OPEN and no Flux final for this turn (§5.3-1):
        # otherwise the text would go into no turn at all, i.e. open a ghost turn.
        if (
            self._muted
            or not self._local_open
            or self._turn is None
            or self._turn.final_seen
        ):
            return
        if self._wait_s == 0:
            await self._promote()
            return
        await self._cancel_wait()
        self._wait_task = self.create_task(
            self._wait_then_promote(), name="hybrid-wait"
        )

    # ---- the final held for the next local turn (D-13) ------------------
    async def _hold(
        self,
        frame: TranscriptionFrame,
        direction: FrameDirection,
        turn: FluxTurn,
        *,
        tail: str | None = None,
    ) -> None:
        """No local turn open → keep the text (only its ``tail`` when the rest already went
        out) for the next local turn; deliver it on its own when ``hold_ms`` expires or the
        pipeline ends."""
        self.stats["final_held_no_local_turn"] += 1
        previous = await self._take_held()
        if previous is not None:
            superseded, superseded_turn = previous
            if superseded_turn is not turn:
                # Flux's finals are cumulative only *within* one turn: a final of
                # another turn does not carry this text, so dropping it would lose the
                # very utterance D-13 exists to keep. Same turn = second final, which
                # does carry it, so replacing it silently stays correct.
                await self._release_held_as_message(
                    superseded, direction, superseded_turn
                )
        turn.held_text = frame.text
        held = HeldTranscriptionFrame(
            tail or frame.text,
            frame.user_id,
            frame.timestamp,
            language=frame.language,
            result=frame.result,
            finalized=frame.finalized,
            stt_turn=turn.number,
        )
        if self._hold_s == 0:
            await self._release_held_as_message(held, direction, turn)
            return

        async def expire():
            await asyncio.sleep(self._hold_s)
            entry = self._held
            # Cleared by hand instead of through ``_take_held``: this task must never be
            # the one cancelling itself.
            self._held = None
            if entry is not None:
                held_frame, _task, held_turn = entry
                await self._release_held_as_message(held_frame, direction, held_turn)

        self._held = (held, self.create_task(expire(), name="hybrid-hold"), turn)

    async def _take_held(self) -> tuple[HeldTranscriptionFrame, FluxTurn] | None:
        """Pop the held final with the Flux turn that produced it, stopping its timer.

        Never call it from that timer, which would cancel the caller."""
        if self._held is None:
            return None
        frame, task, turn = self._held
        self._held = None
        await self.cancel_task(task)
        return frame, turn

    async def _release_held_as_message(
        self,
        frame: HeldTranscriptionFrame,
        direction: FrameDirection,
        turn: FluxTurn,
    ) -> None:
        self.stats["held_released_as_message"] += 1
        await self._forward(frame, direction)
        # Booked against the turn that produced it, like every other release: a second
        # final of that turn must then diff against this text instead of repeating it.
        turn.emitted = turn.held_text

    async def _release_held_into_turn(self) -> None:
        """A local turn opened while a final was held: hand the text to that turn."""
        entry = await self._take_held()
        if entry is None:
            return
        # Attributed to the Flux turn that produced it, never to whichever turn is
        # current. Booked against a newer turn, this text becomes what that turn's own
        # words are diffed against: its interim reads as a rewrite of it, and its final
        # replaces it away (D-11), destroying an utterance already in the aggregation.
        frame, held_turn = entry
        self.stats["held_released_into_turn"] += 1
        await self._forward(frame, FrameDirection.DOWNSTREAM)
        # After the push, as in ``_promote``: a final arriving inside it must not see
        # ``emitted`` set for text that never left.
        held_turn.emitted = held_turn.held_text

    async def _on_flux_stop(self) -> None:
        if self._turn is not None and not self._turn.final_seen:
            self._turn.stop_seen = True
            if self._turn.cut_short is not None:
                await self._deliver_cut_short(self._turn, self._turn.cut_short)
        self.stats["discarded_ProposedUserStoppedSpeakingFrame"] += 1

    def _cut_short_as_interim(
        self, frame: TranscriptionFrame
    ) -> InterimTranscriptionFrame:
        # The STT's socket closed mid-turn (``_end_turn_cut_short``), so this is the last
        # interim again and not one of the finals ``_on_flux_final`` reconciles. The stop
        # proposal right behind it delivers what the turn still owes.
        if frame.text.strip():
            self._turn_or_new().cut_short = frame
        return InterimTranscriptionFrame(
            frame.text,
            frame.user_id,
            frame.timestamp,
            frame.language,
            result=frame.result,
        )

    async def _deliver_cut_short(self, turn: FluxTurn, frame: TranscriptionFrame):
        """Send what a turn cut short still owes: nothing else will bring its text."""
        await self._cancel_wait()
        if turn.emitted is None:
            owed = frame.text
        else:
            owed = token_delta(turn.emitted, frame.text)
        if owed == "":
            return
        if not self._local_open:
            # A rewrite (``None``) goes whole, as in D-12: nothing is left to replace.
            await self._hold(frame, FrameDirection.DOWNSTREAM, turn, tail=owed)
        elif owed is None:
            # D-11: the promoted text is still pending in the open local turn.
            await self._forward(
                TranscriptionReplaceFrame(
                    frame.text,
                    frame.user_id,
                    frame.timestamp,
                    finalized=False,
                    stt_turn=turn.number,
                ),
                FrameDirection.DOWNSTREAM,
            )
            turn.emitted = frame.text
        else:
            await self._promote()

    async def _on_flux_final(
        self, frame: TranscriptionFrame, direction: FrameDirection
    ):
        # The turn is NOT cleared here: it lives on with ``final_seen``/``emitted`` until
        # Flux's next StartOfTurn, so a second final extends it (§5.3-8/9/13).
        self.stats["finals_received"] += 1
        turn = self._turn_or_new()
        await self._cancel_wait()
        second_final = turn.final_seen
        if second_final:
            # §5.3-9: a second final for the same Flux turn extends what already went
            # out instead of opening a new turn with the whole text.
            self.stats["second_final_retained"] += 1
        turn.final_seen = True
        emitted, text = turn.emitted, frame.text
        if not text.strip():
            # A blank final carries no text, so it adds nothing and must never reach
            # ``token_delta``, which reads "fewer tokens than emitted" as a rewrite.
            # Dropping it also keeps a blank out of the replace/orphan/hold branches
            # and out of the aggregator, where it would open a ghost turn.
            # Logged because it shares ``dup_avoided`` with "the final repeated what
            # we already sent": the counter alone cannot tell the two apart.
            logger.debug(f"{self}: blank final dropped, it adds no text")
            self.stats["dup_avoided"] += 1
            return
        if emitted is None:
            if self._local_open:
                self.stats["passthrough_final"] += 1
                await self._forward(frame, direction)
                turn.emitted = text
            else:
                await self._hold(frame, direction, turn)
            return
        delta = token_delta(emitted, text)
        if delta == "":
            self.stats["dup_avoided"] += 1
            return
        if not self._local_open:
            # D-12: the local turn closed before the final, so what the final adds
            # beyond it is real speech nobody received → deliver it as a message of its
            # own rather than drop it. A rewrite goes whole: there is no pending
            # aggregation left to replace.
            if delta is None:
                self.stats["orphan_rewrite_emitted"] += 1
                payload = text
            else:
                self.stats["orphan_emitted"] += 1
                payload = delta
            await self._forward(
                TranscriptionFrame(
                    payload, frame.user_id, frame.timestamp, finalized=True
                ),
                direction,
            )
            turn.emitted = text
            return
        if delta is None:
            if second_final:
                # A second final is not a correction of an interim: this turn already had
                # a final, so what is pending downstream is text that final confirmed (a
                # duplicate first final leaves the promoted interim standing), and a
                # replace would wipe it. Flux's finals are cumulative inside a turn, so
                # one that does not extend the first is speech nobody received → append
                # it as a message of its own.
                self.stats["second_final_appended"] += 1
                await self._forward(
                    TranscriptionFrame(
                        text, frame.user_id, frame.timestamp, finalized=True
                    ),
                    direction,
                )
                turn.emitted = text
                return
            # D-11: the promoted interim is still pending in the open local turn →
            # replace it, never concatenate.
            self.stats["rewrite_replaced"] += 1
            await self._forward(
                TranscriptionReplaceFrame(
                    text, frame.user_id, frame.timestamp, stt_turn=turn.number
                ),
                direction,
            )
            turn.emitted = text
            return
        await self._forward(
            TranscriptionFrame(delta, frame.user_id, frame.timestamp, finalized=True),
            direction,
        )
        self.stats["delta_emitted"] += 1
        turn.emitted = text

    @staticmethod
    def _adds_words(high_water: str, text: str) -> bool:
        delta = token_delta(high_water, text)
        if delta is None:  # a rewrite: new speech only if it is longer than the mark
            return token_count(text) > token_count(high_water)
        return bool(delta)

    # ---- frame routing -------------------------------------------------
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if direction == FrameDirection.UPSTREAM:
            # Aggregator-originated broadcasts (agg:1186-1199, :1236, :1241, :1290, :1112-1115).
            if isinstance(frame, UserStartedSpeakingFrame):
                self._local_open = True
                await self._release_held_into_turn()
            elif isinstance(frame, UserStoppedSpeakingFrame):
                self._local_open = False
                if self._turn is not None:
                    self._turn.local_closed = True
                await self._cancel_wait()
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                await self._on_local_vad_stop()
            elif isinstance(frame, UserMuteStartedFrame):
                self._muted = True
                await self._cancel_wait()
            elif isinstance(frame, UserMuteStoppedFrame):
                self._muted = False
            elif isinstance(frame, InterruptionFrame):
                # Queues were flushed (fp:871-890); interims are idempotent for the
                # aggregator, so re-send the last one to re-arm the start strategies.
                await self._cancel_wait()
                # ``final_seen``: the turn now outlives its final, and re-arming with an
                # interim that final already superseded would open a ghost turn. The same
                # goes for a turn cut short, whose stop proposal delivers its text.
                if (
                    self._turn is not None
                    and not self._turn.final_seen
                    and self._turn.cut_short is None
                    and self._turn.interim_frame is not None
                ):
                    self.stats["reemitted_interim"] += 1
                    f = self._turn.interim_frame
                    await self.push_frame(
                        InterimTranscriptionFrame(f.text, f.user_id, f.timestamp)
                    )
            await self.push_frame(frame, direction)
            return

        # DOWNSTREAM: STT-originated frames. Both proposals are discarded, also under mute.
        if isinstance(frame, ProposedUserStartedSpeakingFrame):
            # Flux's StartOfTurn is the single reset point (§5.3-8/13): not the stop
            # proposal, and not the final either, since a second one may still extend it.
            if (
                self._turn is not None
                and self._turn.stop_seen
                and not self._turn.final_seen
            ):
                self.stats["turn_closed_without_final"] += 1
            await self._cancel_wait()
            self._turn = FluxTurn()
            self.stats["discarded_ProposedUserStartedSpeakingFrame"] += 1
            return
        if isinstance(frame, ProposedUserStoppedSpeakingFrame):
            await self._on_flux_stop()
            return
        if isinstance(frame, TranscriptionFrame) and not frame.finalized:
            frame = self._cut_short_as_interim(frame)
        if isinstance(frame, InterimTranscriptionFrame):
            turn = self._turn_or_new()
            high_water = turn.high_water
            turn.last_interim = frame.text
            turn.interim_frame = frame
            # B2 log #2: after the local close, an ``Update`` that repeats, rewrites
            # (``None``) or shortens the text would open a turn, and so would one that
            # restores words a shorter one dropped: only words beyond the longest text
            # seen for this turn pass, also when Flux rewrites an earlier word on the way
            # (a rewrite with more tokens than the mark). Before any local close nothing
            # is late: the interims are what opens the local turn (min_words counts them).
            if (
                not self._local_open
                and turn.local_closed
                and high_water is not None
                and not self._adds_words(high_water, frame.text)
            ):
                self.stats["late_interim_dropped"] += 1
                return
            # A shorter interim (a prefix of the mark) does not lower it; an extension
            # or a rewrite forwarded while the local turn is open replaces it.
            if high_water is None or token_delta(frame.text, high_water) is None:
                turn.high_water = frame.text
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, TranscriptionFrame):
            await self._on_flux_final(frame, direction)
            return
        if isinstance(frame, (EndFrame, CancelFrame)):
            await self._cancel_wait()
            entry = await self._take_held()
            if entry is not None and isinstance(frame, EndFrame):
                # Last chance to deliver speech the local VAD never claimed. On a
                # CancelFrame the pipeline is being torn down, so it is dropped instead.
                held, held_turn = entry
                await self._release_held_as_message(
                    held, FrameDirection.DOWNSTREAM, held_turn
                )
            self._turn = None
            if self.stats:
                logger.info(f"{self}: hybrid turn stats {dict(self.stats)}")
        await self.push_frame(frame, direction)
