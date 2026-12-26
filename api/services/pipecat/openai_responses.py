"""OpenAI Responses LLM with declared reasoning and deferred node transitions.

Two gaps keep pipecat's Responses service from replacing chat/completions in
a workflow (VOZ-BUG-03):

- With no ``reasoning`` configured it picks the effort from its own table
  (``_maybe_apply_thinking_default``), the lowest one per model: ``none`` on
  gpt-6-luna, which drops quality. Here the matrix default is declared instead.
- Dograh's chat service holds a node transition the model calls in the same
  response it speaks until that speech has played (``BotStoppedSpeakingFrame``),
  so the next node's prompt never cuts the reply. The Responses service runs
  it at once; the deferral is ported here.
"""

from collections.abc import Sequence

from loguru import logger

from api.services.pipecat.openai_efforts import row_for
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallsFromLLMInfoFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM
from pipecat.services.openai.responses.llm import OpenAIResponsesHttpLLMService
from pipecat.utils.text.alnum_utils import has_alnum
from pipecat.utils.types import assert_given


class DograhOpenAIResponsesLLMService(OpenAIResponsesHttpLLMService):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # The override below decides on every request. Only pipecat's own hook
        # reads this flag: it keeps pipecat's table off should the hook be
        # renamed again and the override stop applying.
        self._settings.use_provider_thinking_default = True
        self._response_text = ""
        self._pending_node_transition_function_calls: list[FunctionCallFromLLM] = []

    def _maybe_apply_thinking_default(self, params: dict):
        """Declare the matrix default on a request that carries no reasoning.

        pipecat calls this last on every request, so an effort that is already
        there stays. Without one, the model does not reason (nothing to
        declare) or the service was built outside the factory.
        """
        if "reasoning" in params:
            return
        effort = row_for(assert_given(self._settings.model)).default
        if effort is not None:
            params["reasoning"] = {"effort": effort}
            params["include"] = ["reasoning.encrypted_content"]

    async def _process_context(self, context: LLMContext):
        if self._pending_node_transition_function_calls:
            logger.warning(
                f"{self}: discarding "
                f"{len(self._pending_node_transition_function_calls)} deferred "
                "node-transition calls never released by TTS"
            )
        self._pending_node_transition_function_calls = []
        self._response_text = ""
        await super()._process_context(context)

    async def _push_llm_text(self, text: str):
        self._response_text += text
        await super()._push_llm_text(text)

    async def run_function_calls(self, function_calls: Sequence[FunctionCallFromLLM]):
        """Hold a batch with a node transition until the spoken reply ends.

        The batch is kept whole, as the chat service does: splitting it would
        drop pipecat's shared function-call group. Unspeakable text never
        produces the ``BotStoppedSpeakingFrame`` that releases it, so it does
        not count; speculative calls must stay cancellable, so they run.
        The batch is announced first, so the llm span records a transition
        that runs after the span has closed (service_decorators.py:999-1006).
        """
        await self.push_frame(
            FunctionCallsFromLLMInfoFrame(function_calls=list(function_calls)),
            direction=FrameDirection.DOWNSTREAM,
        )
        if (
            not self._speculation_gate.is_speculating
            and has_alnum(self._response_text)
            and any(
                self._function_is_node_transition(fc.function_name)
                for fc in function_calls
            )
        ):
            self._pending_node_transition_function_calls = list(function_calls)
            logger.debug(
                f"{self}: Deferring {len(function_calls)} node-transition "
                "function calls until after TTS"
            )
            return
        await super().run_function_calls(function_calls)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, BotStoppedSpeakingFrame)
            and self._pending_node_transition_function_calls
        ):
            function_calls = self._pending_node_transition_function_calls
            self._pending_node_transition_function_calls = []
            logger.debug(
                f"{self}: Executing {len(function_calls)} deferred node-transition "
                "function calls after TTS"
            )
            await super().run_function_calls(function_calls)
