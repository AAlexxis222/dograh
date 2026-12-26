"""The LLM a visit extracts variables with: one it already has, or a client of its own.
And the retry of the client builds that run after the call."""

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import ServiceProviders
from api.services.pipecat.service_factory import create_llm_service
from api.services.pipecat.service_tuning import llm_tuning_applies
from api.services.security.egress_guard import (
    EgressBlocked,
    RefusalKind,
    build_resolving_service_hosts,
)

RETRY_DELAYS = (2.0, 5.0)
_attempts_left: ContextVar[bool] = ContextVar("build_attempts_left", default=False)


def build_will_be_repeated(exc: Exception) -> bool:
    """Whether ``retry_unresolved_host`` repeats the build that failed with ``exc``: only when
    the provider's host did not resolve, and not after the last attempt. The service factory
    asks it too, so that it reports only a failure that stands."""
    refusal = exc.__cause__
    return (
        _attempts_left.get()
        and isinstance(refusal, EgressBlocked)
        and refusal.kind is RefusalKind.UNRESOLVED
    )


async def retry_unresolved_host[T](build: Callable[[], Awaitable[T]]) -> T:
    """The URL check resolves the provider's host while the client is built, so a failed
    lookup gets here the attempts a network error gets in the request. Any other build
    failure is final."""
    for delay in RETRY_DELAYS:
        token = _attempts_left.set(True)
        try:
            return await build()
        except Exception as exc:
            if not build_will_be_repeated(exc):
                raise
        finally:
            _attempts_left.reset(token)
        await asyncio.sleep(delay)
    return await build()


async def resolve_extraction_llm(
    user_config: EffectiveAIModelConfiguration,
    *,
    shared_llm: Any,
    shared_role: str,
    needed: bool,
    tuning: dict[str, Any] | None,
    correlation_id: str | None,
) -> Any:
    """Return ``shared_llm``, or a client of its own where extraction cannot share it.

    It cannot where extraction is billed separately, or where the shared instance, built
    for ``shared_role``, was not tuned exactly as extraction would be: sharing it would
    either leak its knobs into extraction or deny it the ones scope.extraction granted.
    Everywhere else it shares, so a visit does not quietly double its provider connections.
    """
    if not needed:
        return shared_llm
    billed_separately = user_config.llm.provider == ServiceProviders.DOGRAH.value
    tuned_alike = llm_tuning_applies(tuning, shared_role) == llm_tuning_applies(
        tuning, "extraction"
    )
    if tuned_alike and not billed_separately:
        return shared_llm
    return await build_resolving_service_hosts(
        create_llm_service,
        user_config,
        correlation_id=correlation_id,
        usage_context="variable_extraction" if billed_separately else None,
        tuning=tuning,
        role="extraction",
    )
