"""OpenAI Responses LLM with declared reasoning and deferred node transitions.

Three gaps keep pipecat's Responses service from replacing chat/completions in
a workflow (VOZ-BUG-03):

- With no ``reasoning`` configured it picks the effort from its own table
  (``_maybe_apply_thinking_default``), the lowest one per model: ``none`` on
  gpt-6-luna, which drops quality. Here the matrix default is declared instead.
- pipecat's chat service holds a node transition that is the only call of a
  spoken response until that speech has played (``BotStoppedSpeakingFrame``),
  so it does not cut the reply; a batch with other tools runs whole and at
  once. The Responses service runs every call at once; here they go through
  the same shared code as chat.
- A reply's encrypted reasoning goes into the history that a fallback shares, but only
  the account that made it can read it, and OpenAI refuses it in a request to a model
  that does not reason. Here it is marked with its connection and its model.
"""

import hashlib
import json
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from api.services.pipecat.openai_efforts import row_for
from pipecat.adapters.llm.services.open_ai_responses_adapter import (
    OpenAIResponsesLLMAdapter,
)
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallsFromLLMInfoFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM
from pipecat.services.openai.responses.llm import OpenAIResponsesHttpLLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.text.alnum_utils import has_alnum
from pipecat.utils.types import assert_given


@dataclass
class _Response:
    generation: int
    text: str = ""


# The response being streamed, unset once its tool calls are handed over. A
# context variable and not an attribute, so that a response which outlives the
# start of the next one keeps its own, as the locals of the chat service do.
_response: ContextVar[_Response | None] = ContextVar("_response", default=None)


class DograhOpenAIResponsesAdapter(OpenAIResponsesLLMAdapter):
    """Keep opaque messages out of the requests of another connection or model.

    Pipecat leaves out of a request the opaque messages whose id is not the adapter's;
    text and tool history reach every one.
    """

    connection_scope: str | None = None
    settings: LLMSettings | None = None

    @property
    def id_for_llm_specific_messages(self) -> str:
        # Read on every use: the settings of a live service can change its model.
        model = self.settings.model if self.settings else ""
        return f"{super().id_for_llm_specific_messages}/{self.connection_scope}/{model}"

    def create_llm_specific_message(
        self, message: Any, *, is_metadata: bool = False
    ) -> LLMSpecificMessage:
        """Mark reasoning as data that another reader leaves out without an error."""
        return super().create_llm_specific_message(
            message, is_metadata=is_metadata or message.get("type") == "reasoning"
        )


class DograhOpenAIResponsesLLMService(OpenAIResponsesHttpLLMService):
    adapter_class = DograhOpenAIResponsesAdapter

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Read from the client, which has filled in the default address. A hash,
        # because the id is stored with the history. A connection with several keys
        # takes one at random per build: a rebuild may lose reasoning, never a turn.
        connection = [self._client.api_key, str(self._client.base_url)]
        adapter = self.get_llm_adapter()
        adapter.connection_scope = hashlib.sha256(
            json.dumps(connection).encode()
        ).hexdigest()
        adapter.settings = self._settings
        # The override below decides on every request. Only pipecat's own hook
        # reads this flag: it keeps pipecat's table off should the hook be
        # renamed again and the override stop applying.
        self._settings.use_provider_thinking_default = True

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
        token = _response.set(_Response(self._begin_tool_response()))
        try:
            await super()._process_context(context)
        finally:
            _response.reset(token)

    async def _push_llm_text(self, text: str):
        if response := _response.get():
            response.text += text
        await super()._push_llm_text(text)

    async def run_function_calls(self, function_calls: Sequence[FunctionCallFromLLM]):
        """Hand a response's calls to the shared deferral, as the chat service does.

        That code comes back here with the calls that are ready to run, at once
        or when the speech has ended: by then no response is set. The batch is
        announced first, so the llm span records a transition that runs after
        the span has closed (service_decorators.py:999-1006).
        """
        response = _response.get()
        if response is None:
            await super().run_function_calls(function_calls)
            return
        _response.set(None)
        await self.push_frame(
            FunctionCallsFromLLMInfoFrame(function_calls=list(function_calls)),
            direction=FrameDirection.DOWNSTREAM,
        )
        # Unspeakable text never produces the BotStoppedSpeakingFrame that
        # releases a deferred transition, so it does not count.
        await self._run_or_defer_function_calls(
            list(function_calls),
            text_generated=has_alnum(response.text),
            response_generation=response.generation,
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStoppedSpeakingFrame):
            await self._run_pending_node_transition_function_calls(frame)
