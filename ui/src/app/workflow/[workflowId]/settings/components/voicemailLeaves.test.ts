import { describe, expect, it } from "vitest";

import { createUuid } from "@/lib/uuid";
import type { AnswerMessage, VoicemailDetectionConfiguration } from "@/types/workflow-configurations";

import { classifierPromptToStore, voicemailPatch } from "./voicemailLeaves";

const inherited: VoicemailDetectionConfiguration = {
    enabled: true, use_workflow_llm: false, provider: "groq", model: "llama", voicemail_action: "hangup",
};

describe("voicemail settings save", () => {
    it("sends only the leaves the user edited", () => {
        expect(voicemailPatch(inherited, inherited, {})).toEqual({ set: [], unset: [] });
        expect(voicemailPatch(inherited, { ...inherited, enabled: false }, {}))
            .toEqual({ set: [{ path: ["voicemail_detection", "enabled"], value: false }], unset: [] });
    });

    it("leaves the stored classifier model alone while the workflow LLM is used", () => {
        const stored = { ...inherited, use_workflow_llm: true, api_key: createUuid() };
        expect(voicemailPatch(stored, { ...stored, enabled: false }, { voicemail_detection: stored }))
            .toEqual({ set: [{ path: ["voicemail_detection", "enabled"], value: false }], unset: [] });
    });

    it("stores a typed classifier key with the inherited provider and model it was typed for", () => {
        const typed = createUuid();
        expect(voicemailPatch(inherited, { ...inherited, api_key: typed }, {}).set).toEqual(expect.arrayContaining([
            { path: ["voicemail_detection", "provider"], value: "groq" },
            { path: ["voicemail_detection", "model"], value: "llama" },
            { path: ["voicemail_detection", "api_key"], value: typed },
        ]));
        // A key that was cleared, or typed for a provider the workflow stores, needs neither.
        const own = { voicemail_detection: { provider: "groq", model: "llama" } };
        expect(voicemailPatch(inherited, { ...inherited, api_key: typed }, own).set).toHaveLength(1);
        expect(voicemailPatch({ ...inherited, api_key: typed }, { ...inherited, api_key: "" }, {}).set).toHaveLength(1);
        // A provider changed with the key is sent once.
        expect(voicemailPatch(inherited, { ...inherited, provider: "openai", api_key: typed }, {}).set).toHaveLength(3);
    });
});

describe("voicemail and screening messages", () => {
    const NO_RECORDING = { recording_id: null, recording_pk: null };
    const sent = (leaf: string, before: AnswerMessage | undefined, after: AnswerMessage) =>
        voicemailPatch({ ...inherited, [leaf]: before }, { ...inherited, [leaf]: after }, {}).set.map(({ value }) => value);

    it.each(["voicemail_message", "screening_message"])("compares a %s by its text and the recording it names", (leaf) => {
        for (const before of [{ text: "House" }, { text: "House", recording_id: null }, { text: "House", ...NO_RECORDING }]) {
            expect(sent(leaf, before, { text: "House", ...NO_RECORDING })).toEqual([]);
        }
        expect(sent(leaf, { recording_pk: 3 }, { recording_id: null, recording_pk: 3 })).toEqual([]);

        const written = { text: "House", ...NO_RECORDING };
        for (const before of [undefined, { text: "Other" }, { text: "House", recording_pk: 3 }, { text: "House", recording_id: "rec-3" }]) {
            expect(sent(leaf, before, written)).toEqual([written]);
        }
        const recorded = { recording_id: null, recording_pk: 4 };
        expect(sent(leaf, { recording_pk: 3 }, recorded)).toEqual([recorded]);
    });

    it.each(["voicemail_message", "screening_message"])("takes a %s with nothing to play for none at all", (leaf) => {
        // Blank text plays nothing either, as the server reads it.
        for (const emptied of [{ text: "", ...NO_RECORDING }, { text: "  ", ...NO_RECORDING }]) {
            for (const before of [undefined, {}, { text: "" }]) expect(sent(leaf, before, emptied)).toEqual([]);
            for (const before of [{ text: "House" }, { recording_pk: 3 }, { recording_id: "rec-3" }]) {
                expect(sent(leaf, before, emptied)).toEqual([emptied]);
            }
        }
    });
});

describe("classifier instructions", () => {
    it("stores custom text and nothing for the built-in one", () => {
        expect(classifierPromptToStore("  Contestador ", "Built-in\n", undefined)).toBe("Contestador");
        expect(classifierPromptToStore("Built-in", "Built-in\n", undefined)).toBeUndefined();
        expect(classifierPromptToStore("", "Built-in\n", undefined)).toBeUndefined();
    });

    it("goes back to the built-in ones when the organization sets its own", () => {
        const init = { ...inherited, system_prompt: "House text" };
        for (const text of ["", "Built-in"]) {
            const system_prompt = classifierPromptToStore(text, "Built-in\n", "House text");
            expect(voicemailPatch(init, { ...init, system_prompt }, {}))
                .toEqual({ set: [{ path: ["voicemail_detection", "system_prompt"], value: "" }], unset: [] });
        }
    });
});
