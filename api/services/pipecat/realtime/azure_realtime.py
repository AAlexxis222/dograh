"""Azure authentication and transport with Dograh's OpenAI realtime behavior."""

from typing import Self

from loguru import logger

from api.services.pipecat.realtime.openai_realtime import DograhOpenAIRealtimeLLMService
from api.services.security.egress_guard import EgressTarget
from pipecat.services.azure.realtime import llm as azure_realtime_llm
from pipecat.services.azure.realtime.llm import AzureRealtimeLLMService


class DograhAzureRealtimeLLMService(
    DograhOpenAIRealtimeLLMService, AzureRealtimeLLMService
):
    """Share OpenAI conversation handling while retaining Azure's constructor."""

    # Set through pinned_to when the guard checked the endpoint: the socket then opens on that address.
    _egress_target: EgressTarget = EgressTarget()

    def pinned_to(self, target: EgressTarget) -> Self:
        """Open the socket on the address the guard checked (none: as pipecat does); returns the service."""
        self._egress_target = target
        return self

    async def _connect(self):
        if self._egress_target.address is None:
            return await super()._connect()
        # Pipecat's body (azure/realtime/llm.py:109-129) with the connection pinned to the checked address.
        try:
            if self._websocket:
                # Here we assume that if we have a websocket, we are connected. We
                # handle disconnections in the send/recv code paths.
                return

            if self._token_provider:
                headers = {"Authorization": f"Bearer {await self._token_provider()}"}
            else:
                headers = {"api-key": self.api_key}

            logger.info(f"Connecting to {self.base_url}")
            self._websocket = await azure_realtime_llm.websocket_connect(
                uri=self.base_url,
                additional_headers=headers,
                host=self._egress_target.address,
                proxy=None,
            )
            self._receive_task = self.create_task(self._receive_task_handler())
        except Exception as e:
            await self.push_error(error_msg=f"initialization error: {e}", exception=e)
            self._websocket = None
