import {
    buildConfigurationPatch,
    type ConfigurationPatch,
    hasPath,
    isDeepEqual,
    leafKey,
    type SparseDocument,
} from "@/lib/workflowConfigurationLeaves";
import type { AnswerMessage, VoicemailDetectionConfiguration } from "@/types/workflow-configurations";

import { readAnswerSupervisorSettings } from "../../components/AnswerSupervisorFields";

export const VOICEMAIL_ROOT = "voicemail_detection";

/** The classifier model shown and stored for a block that names none. */
export const DEFAULT_CLASSIFIER_PROVIDER = "openai";
export const DEFAULT_CLASSIFIER_MODEL = "gpt-4.1";

// The form as the leaves it stores. While the workflow LLM is used the server
// keeps the classifier model stored before, and the form says nothing about it.
export const voicemailLeaves = (form: VoicemailDetectionConfiguration): Record<string, unknown> => ({
    ...readAnswerSupervisorSettings(form),
    enabled: form.enabled,
    use_workflow_llm: form.use_workflow_llm,
    system_prompt: form.system_prompt,
    ...(form.use_workflow_llm ? { provider: undefined, model: undefined, api_key: undefined } : {
        provider: form.provider || DEFAULT_CLASSIFIER_PROVIDER,
        model: form.model || DEFAULT_CLASSIFIER_MODEL,
        api_key: form.api_key,
    }),
});

/**
 * The classifier instructions to store for the text in the box. Only text that
 * differs from the built-in instructions is stored, so a workflow that never
 * customized them keeps following platform updates instead of freezing today's
 * copy. Clearing the box goes back to the built-in ones: by storing nothing or,
 * when the organization sets its own, an empty text, which overrides those and
 * which the classifier reads as "use the built-in ones".
 */
export function classifierPromptToStore(text: string, builtIn: string, inherited: string | undefined): string | undefined {
    const trimmed = text.trim();
    if (trimmed && trimmed !== builtIn.trim()) return trimmed;
    return inherited ? "" : undefined;
}

// A message without a recording may say so with null or with no key at all.
const comparable = (value: unknown): unknown => {
    if (typeof value !== "object" || value === null) return value;
    const message: AnswerMessage = value;
    return { ...message, recording_id: message.recording_id ?? null, recording_pk: message.recording_pk ?? null };
};

/**
 * What a save of the voicemail form sends: only the leaves that differ from
 * what the form was opened with (`init`), so an inherited one stays inherited
 * and an untouched key stays as stored. A typed key takes the provider and model
 * on screen with it, inherited or not: stored alone, it would be sent to whatever
 * provider the organization names later.
 */
export function voicemailPatch(
    init: VoicemailDetectionConfiguration,
    form: VoicemailDetectionConfiguration,
    own: SparseDocument,
): ConfigurationPatch {
    const before = voicemailLeaves(init);
    const after = voicemailLeaves(form);
    const edited = Object.entries(after)
        .filter(([leaf, value]) => !isDeepEqual(comparable(value), comparable(before[leaf])))
        .map(([leaf, value]) => ({ path: [VOICEMAIL_ROOT, leaf], value }));
    const patch = buildConfigurationPatch({ [VOICEMAIL_ROOT]: before }, own, edited);
    if (after.api_key && after.api_key !== before.api_key) {
        for (const leaf of ["provider", "model"]) {
            const path = [VOICEMAIL_ROOT, leaf];
            const sent = patch.set.some((item) => leafKey(item.path) === leafKey(path));
            if (!sent && !hasPath(own, path)) patch.set.push({ path, value: after[leaf] });
        }
    }
    return patch;
}
