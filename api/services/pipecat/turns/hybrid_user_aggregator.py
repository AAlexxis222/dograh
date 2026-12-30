"""User aggregator for the hybrid turn mode (spec §6.1.1).

Identical to ``LLMUserAggregator`` except that a ``TranscriptionReplaceFrame`` replaces what
the pending aggregation holds of its STT turn. ``build_context_aggregators`` is the single
seam ``run_pipeline`` uses so the stock ``LLMContextAggregatorPair`` stays untouched when the
hybrid is off.
"""

from api.services.pipecat.turns.frames import (
    SttTurnTranscriptionFrame,
    TranscriptionReplaceFrame,
)
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.string import TextPartForConcatenation


class HybridUserAggregator(LLMUserAggregator):
    """The stock user aggregator, plus the replace frame the absorber may send it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # What the latest STT turn put in the aggregation: a replace takes away only this.
        self._stt_turn: int | None = None
        self._stt_turn_parts: list[TextPartForConcatenation] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, TranscriptionReplaceFrame):
            # Drop what the promoted interim put in the pending aggregation, then let the
            # rewritten final take the normal transcription path.
            replacement = SttTurnTranscriptionFrame(
                frame.text,
                frame.user_id,
                frame.timestamp,
                finalized=frame.finalized,
                stt_turn=frame.stt_turn,
            )
            # Only when that path will actually aggregate the replacement: the base drops
            # blank transcriptions (`_handle_transcription`) and every transcription while
            # the user is muted (`_maybe_mute_frame`), and a replace must never destroy
            # more than it replaces.
            if replacement.text.strip() and not self._user_is_muted:
                self._drop_stt_turn(frame.stt_turn)
            frame = replacement
        await super().process_frame(frame, direction)

    def _drop_stt_turn(self, stt_turn: int) -> None:
        """Take one STT turn's text out of the aggregation: the open local turn may also
        hold the words of earlier ones, which nothing will bring again."""
        if stt_turn != self._stt_turn:
            return
        superseded = {id(part) for part in self._stt_turn_parts}
        self._aggregation = [
            part for part in self._aggregation if id(part) not in superseded
        ]
        self._stt_turn_parts = []

    async def _handle_transcription(self, frame: TranscriptionFrame):
        pending = len(self._aggregation)
        await super()._handle_transcription(frame)
        if isinstance(frame, SttTurnTranscriptionFrame):
            if frame.stt_turn != self._stt_turn:
                self._stt_turn, self._stt_turn_parts = frame.stt_turn, []
            self._stt_turn_parts.extend(self._aggregation[pending:])

    async def _on_reset_aggregation(self, controller, strategy):
        # A start strategy resets the aggregation when a transcript is too short to open
        # a turn while the bot speaks (min_words, provisional_vad). The hybrid manufactures
        # short transcripts on purpose: a token delta of a turn already open would wipe
        # the promoted text before it. Inside an open turn the text stays; with no turn
        # open the base's reset stands.
        if controller._user_turn:
            return
        await super()._on_reset_aggregation(controller, strategy)


class HybridContextAggregators:
    """The two halves the pipeline needs, built like ``LLMContextAggregatorPair`` does
    (``llm_response_universal.py`` pair constructor) but with the hybrid user half."""

    def __init__(
        self,
        context: LLMContext,
        *,
        user_params: LLMUserAggregatorParams,
        assistant_params: LLMAssistantAggregatorParams,
        realtime_service_mode: bool | None,
    ):
        self._user = HybridUserAggregator(
            context, params=user_params, _realtime_service_mode=realtime_service_mode
        )
        self._assistant = LLMAssistantAggregator(
            context,
            params=assistant_params,
            _realtime_service_mode=realtime_service_mode,
            _paired_user_aggregator=self._user,
        )

    def user(self) -> HybridUserAggregator:
        return self._user

    def assistant(self) -> LLMAssistantAggregator:
        return self._assistant


def build_context_aggregators(
    context: LLMContext,
    *,
    user_params: LLMUserAggregatorParams,
    assistant_params: LLMAssistantAggregatorParams,
    realtime_service_mode: bool | None,
    hybrid: bool,
) -> LLMContextAggregatorPair | HybridContextAggregators:
    if not hybrid:
        return LLMContextAggregatorPair(
            context,
            assistant_params=assistant_params,
            user_params=user_params,
            realtime_service_mode=realtime_service_mode,
        )
    return HybridContextAggregators(
        context,
        user_params=user_params,
        assistant_params=assistant_params,
        realtime_service_mode=realtime_service_mode,
    )
