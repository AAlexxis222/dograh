import { refusalHint } from "@/lib/knobRefusal";

/**
 * Extract a human-readable message from a backend error response.
 *
 * The generated API client returns `{ error }` on failure (it does not throw),
 * and FastAPI shapes that error as `{ detail: string }`, `{ detail:
 * [{ msg, loc, ... }] }`, or backend validation arrays like `{ detail:
 * [{ model, message }] }`. A refusal is `{ detail: { code, hint, ... } }` and
 * reads as its hint, which says what to do. This normalizes those to a single string so it can
 * be rendered or thrown directly.
 */
export function detailFromError(err: unknown, fallback = "Request failed"): string {
    if (typeof err === "string") return err;
    const e = err as { detail?: unknown };
    if (typeof e?.detail === "string") return e.detail;
    const hint = refusalHint(err);
    if (hint) return hint;
    if (Array.isArray(e?.detail) && e.detail.length > 0) {
        const messages = e.detail
            .map((item) => {
                if (typeof item === "string") return item;
                if (!item || typeof item !== "object") return null;
                const detail = item as { message?: unknown; msg?: unknown; model?: unknown };
                const message = typeof detail.message === "string"
                    ? detail.message
                    : typeof detail.msg === "string"
                        ? detail.msg
                        : null;
                if (!message) return null;
                return typeof detail.model === "string" && detail.model
                    ? `${detail.model}: ${message}`
                    : message;
            })
            .filter((message): message is string => Boolean(message));
        if (messages.length > 0) return messages.join("\n");
    }
    return fallback;
}

/** A settings save landed, but re-reading the configuration failed: the page still shows what was stored before it. */
export class SavedNotReloadedError extends Error {
    constructor() {
        super("Saved, but reloading the configuration failed; reload the page");
    }
}

/**
 * The message of a rejected settings save: it rejects with an Error the hook
 * built (a backend detail, or one of the "not loaded" / "saved but reload
 * failed" states); anything else is a raw API error shape.
 */
export const saveErrorMessage = (error: unknown, fallback: string): string =>
    error instanceof Error && error.message ? error.message : detailFromError(error, fallback);
