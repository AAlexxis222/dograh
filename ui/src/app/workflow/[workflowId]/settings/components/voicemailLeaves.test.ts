import { describe, expect, it } from "vitest";

import { createUuid } from "@/lib/uuid";
import type { VoicemailDetectionConfiguration } from "@/types/workflow-configurations";

import { voicemailPatch } from "./voicemailLeaves";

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
});
