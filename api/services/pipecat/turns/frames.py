"""Frames private to the hybrid turn processors."""

from dataclasses import dataclass, field

from pipecat.frames.frames import (
    DataFrame,
    TranscriptionFrame,
    UninterruptibleFrame,
)


@dataclass
class TranscriptionReplaceFrame(DataFrame, UninterruptibleFrame):
    """The STT rewrote a transcript the absorber already promoted.

    Handled by ``HybridUserAggregator``: what the pending user aggregation holds of that STT
    turn is replaced by ``text`` instead of being appended to (spec §6.1.1 branch 2, D-11).
    Not a ``TranscriptionFrame`` on purpose — the stock aggregator would concatenate it.

    Uninterruptible because the interim it corrects is already in the aggregation: an
    interruption empties the processing queue of everything else (``FrameQueue.reset``),
    which would leave the superseded text as the user's message. Same reasoning as
    ``FunctionCallResultFrame``.
    """

    text: str
    user_id: str
    timestamp: str
    finalized: bool = True
    stt_turn: int = field(kw_only=True)  # only the text of this turn is replaced

    def __str__(self):
        return f"{self.name}(user: {self.user_id}, text: [{self.text}])"


@dataclass
class SttTurnTranscriptionFrame(TranscriptionFrame):
    """Text that a later ``TranscriptionReplaceFrame`` of the same STT turn may replace."""

    stt_turn: int = field(kw_only=True)


@dataclass
class HeldTranscriptionFrame(SttTurnTranscriptionFrame, UninterruptibleFrame):
    """A final the absorber held back and is now releasing (D-13).

    Uninterruptible because the local turn start that releases it makes the aggregator
    broadcast an interruption a few awaits later (``LLMUserAggregator``'s
    ``_on_user_turn_started`` calls ``broadcast_interruption``), and an interruption
    flushes every queued interruptible frame (``FrameProcessor._start_interruption``):
    the text would be counted as delivered and then dropped. Same reasoning as
    ``TranscriptionReplaceFrame``.

    A plain ``TranscriptionFrame`` to everyone else: the aggregator dispatches on
    ``isinstance`` in ``LLMUserAggregator.process_frame``, so nothing else changes.
    """


@dataclass
class PromotedTranscriptionFrame(SttTurnTranscriptionFrame, UninterruptibleFrame):
    """The last interim, promoted on the local VAD stop (``finalized=False``).

    Uninterruptible for the same reason as ``HeldTranscriptionFrame``: the absorber books
    it as delivered the moment it leaves, and the STT's final then only carries what it
    adds beyond it. A queue flush between the absorber and the aggregator would drop the
    promoted words for good while the final's delta still goes out.
    """
