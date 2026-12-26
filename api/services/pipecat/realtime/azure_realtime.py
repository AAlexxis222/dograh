"""Azure authentication and transport with Dograh's OpenAI realtime behavior."""

from typing import Self

from api.services.pipecat.realtime.openai_realtime import DograhOpenAIRealtimeLLMService
from api.services.security.egress_guard import EgressTarget
from pipecat.services.azure.realtime.llm import AzureRealtimeLLMService
from pipecat.services.openai.realtime import llm as openai_realtime_llm


class _CheckedAddressAzureRealtimeLLMService(AzureRealtimeLLMService):
    """Azure's service with its socket opened on the address the URL guard checked.

    A base class under Dograh's mixins, so that BackgroundConnectionMixin starts and cancels this connection as it
    does pipecat's own.
    """

    # Set through pinned_to when the guard checked the endpoint: the socket then opens on that address.
    _egress_target: EgressTarget = EgressTarget()

    def pinned_to(self, target: EgressTarget) -> Self:
        """Open the socket on the address the guard checked (none: as pipecat does); returns the service."""
        self._egress_target = target
        return self

    async def _connect(self):
        if self._egress_target.address is None:
            return await super()._connect()
        # Pipecat's body (OpenAIRealtimeLLMService._connect, which Azure's service inherits since pipecat 1.16) with
        # the connection pinned to the checked address.
        try:
            if self._websocket:
                # Here we assume that if we have a websocket, we are connected. We
                # handle disconnections in the send/recv code paths.
                return
            self._websocket = await openai_realtime_llm.websocket_connect(
                uri=self.base_url,
                additional_headers=await self._auth_headers(),
                host=self._egress_target.address,
                proxy=None,
            )
            self._receive_task = self.create_task(self._receive_task_handler())
        except Exception as e:
            await self.push_error(error_msg=f"Error connecting: {e}", exception=e)
            self._websocket = None


class DograhAzureRealtimeLLMService(
    DograhOpenAIRealtimeLLMService, _CheckedAddressAzureRealtimeLLMService
):
    """Share OpenAI conversation handling while retaining Azure's constructor."""
