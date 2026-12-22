"""The refusal of a stored secret that would go back where it should not (VOZ-AC-B0-28 shape).

``MaskedSecretUnmatched`` is a mask with no stored value it masks; ``SecretDestinationChanged`` is a stored value
that a mask, an omission or an inherited key would send to another destination than the one it was saved for
(VOZ-N0-42). Both carry the same code, which the app handler answers with a 422.
"""

MASKED_SECRET_UNMATCHED = "masked_secret_unmatched"
_UNMATCHED_REASON = "a masked value was sent where no stored value matches it"
_UNMATCHED_HINT = (
    "type the full value again; a mask only keeps the value it was read with"
)
# VOZ-N0-42: the stored secret was saved for another destination than the one this request names.
DESTINATION_CHANGED = "the stored value was saved for another destination (its URL, region or provider changed)"
# At run time a workflow override that moves a service to another destination does not inherit the organization's key.
RUN_TIME_DESTINATION_CHANGED = "the workflow override points this service at another destination and has no key of its own"
RUN_TIME_DESTINATION_CHANGED_HINT = (
    "set the key in the workflow override, or remove its destination change"
)
# At run time a workflow override with its own key is not sent to the destination the organization names.
RUN_TIME_DESTINATION_BORROWED = "the workflow override has its own key but takes the destination from the organization"
RUN_TIME_DESTINATION_BORROWED_HINT = (
    "set the destination in the workflow override, or remove its key"
)


class MaskedSecretUnmatched(Exception):
    """A masked secret came back with no stored value it masks (VOZ-AC-B0-28 shape).

    Storing it would replace the real secret with its mask. Never carries a
    value: ``where`` names the field. ``reason`` and ``hint`` replace the
    default texts when the cause is a changed destination (VOZ-N0-42)."""

    def __init__(
        self, where: str, *, reason: str | None = None, hint: str | None = None
    ):
        self.code, self.where = MASKED_SECRET_UNMATCHED, where
        self.reason = reason or _UNMATCHED_REASON
        self.hint = hint or _UNMATCHED_HINT
        super().__init__(
            f"code={self.code} where={where} reason={self.reason} hint={self.hint}"
        )


class SecretDestinationChanged(MaskedSecretUnmatched):
    """A stored secret refused because its destination changed (VOZ-N0-42), with or without a mask.

    Same code as its base, so every handler and catch of ``MaskedSecretUnmatched`` keeps working."""

    def __init__(
        self, where: str, *, reason: str = DESTINATION_CHANGED, hint: str | None = None
    ):
        super().__init__(where, reason=reason, hint=hint)
