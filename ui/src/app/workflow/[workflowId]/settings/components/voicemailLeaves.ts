import {
    buildConfigurationPatch,
    type ConfigurationPatch,
    isDeepEqual,
    type SparseDocument,
} from "@/lib/workflowConfigurationLeaves";
import type { VoicemailDetectionConfiguration } from "@/types/workflow-configurations";

import { readAnswerSupervisorSettings } from "../../components/AnswerSupervisorFields";

export const VOICEMAIL_ROOT = "voicemail_detection";

// The form as the leaves it stores. While the workflow LLM is used the server
// keeps the classifier model stored before, and the form says nothing about it.
export const voicemailLeaves = (form: VoicemailDetectionConfiguration): Record<string, unknown> => ({
    ...readAnswerSupervisorSettings(form),
    enabled: form.enabled,
    use_workflow_llm: form.use_workflow_llm,
    system_prompt: form.system_prompt,
    ...(form.use_workflow_llm ? { provider: undefined, model: undefined, api_key: undefined } : {
        provider: form.provider || "openai",
        model: form.model || "gpt-4.1",
        api_key: form.api_key,
    }),
});

/**
 * What a save of the voicemail form sends: only the leaves that differ from
 * what the form was opened with (`init`), so an inherited one stays inherited
 * and an untouched key stays as stored.
 */
export function voicemailPatch(
    init: VoicemailDetectionConfiguration,
    form: VoicemailDetectionConfiguration,
    own: SparseDocument,
): ConfigurationPatch {
    const before = voicemailLeaves(init);
    const edited = Object.entries(voicemailLeaves(form))
        .filter(([leaf, value]) => !isDeepEqual(value, before[leaf]))
        .map(([leaf, value]) => ({ path: [VOICEMAIL_ROOT, leaf], value }));
    return buildConfigurationPatch({ [VOICEMAIL_ROOT]: before }, own, edited);
}
