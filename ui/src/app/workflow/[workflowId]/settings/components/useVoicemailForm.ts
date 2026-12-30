import { useEffect, useMemo, useState } from "react";

import type { ConfigurationPatch, LeafPath } from "@/lib/workflowConfigurationLeaves";
import {
    DEFAULT_VOICEMAIL_DETECTION_CONFIGURATION,
    type VoicemailDetectionConfiguration,
    type WorkflowConfigurationState,
} from "@/types/workflow-configurations";

import { readAnswerSupervisorSettings } from "../../components/AnswerSupervisorFields";
import { classifierPromptToStore, VOICEMAIL_ROOT, voicemailPatch } from "./voicemailLeaves";

export const VOICEMAIL_PATH: LeafPath = [VOICEMAIL_ROOT];

/** A stored block as the form shows it. */
const withDefaults = (block: Partial<VoicemailDetectionConfiguration> | undefined): VoicemailDetectionConfiguration => ({
    ...DEFAULT_VOICEMAIL_DETECTION_CONFIGURATION,
    ...block,
});

/** The controls of the form, opened on one block; `show` puts them all on another. */
function useVoicemailFields(opened: VoicemailDetectionConfiguration) {
    const [enabled, setEnabled] = useState(opened.enabled);
    const [useWorkflowLlm, setUseWorkflowLlm] = useState(opened.use_workflow_llm);
    const [provider, setProvider] = useState(opened.provider || "openai");
    const [model, setModel] = useState(opened.model || "gpt-4.1");
    const [apiKey, setApiKey] = useState(opened.api_key || "");
    const [answerSettings, setAnswerSettings] = useState(readAnswerSupervisorSettings(opened));
    const show = (block: VoicemailDetectionConfiguration) => {
        setEnabled(block.enabled);
        setUseWorkflowLlm(block.use_workflow_llm);
        setProvider(block.provider || "openai");
        setModel(block.model || "gpt-4.1");
        setApiKey(block.api_key || "");
        setAnswerSettings(readAnswerSupervisorSettings(block));
    };
    return {
        values: { enabled, useWorkflowLlm, provider, model, apiKey, answerSettings },
        setters: { setEnabled, setUseWorkflowLlm, setProvider, setModel, setApiKey, setAnswerSettings },
        show,
    };
}

/** The classifier instructions box: its text and what a save stores for it. */
function useClassifierPrompt(savedPrompt: string | undefined, builtIn: string, inherited: string | undefined) {
    const [systemPrompt, setSystemPrompt] = useState(savedPrompt || "");
    const [promptEdited, setPromptEdited] = useState(false);

    // The defaults endpoint resolves after first paint. A workflow that saved its
    // own instructions keeps showing those; one that never did starts from the
    // built-in text so it can be edited rather than written from scratch.
    useEffect(() => {
        if (promptEdited) return;
        setSystemPrompt(savedPrompt || builtIn);
    }, [builtIn, promptEdited, savedPrompt]);

    const nextPrompt = promptEdited ? classifierPromptToStore(systemPrompt, builtIn, inherited) : savedPrompt;
    return {
        systemPrompt,
        nextPrompt,
        /** Puts a text in the box that the built-in one no longer replaces. */
        writePrompt: (text: string) => {
            setPromptEdited(true);
            setSystemPrompt(text);
        },
        /** After a save, the box follows what was stored again. */
        settlePrompt: () => {
            setSystemPrompt(nextPrompt || builtIn);
            setPromptEdited(false);
        },
    };
}

/** The voicemail form: its controls, the way back to the organization's block and what a save sends. */
export function useVoicemailForm(configuration: WorkflowConfigurationState, builtInPrompt: string) {
    const voicemailDetection = configuration.effective.voicemail_detection;
    const organization = configuration.base.voicemail_detection;
    const stored = withDefaults(voicemailDetection);
    const { values, setters, show } = useVoicemailFields(stored);
    const { systemPrompt, nextPrompt, writePrompt, settlePrompt } = useClassifierPrompt(stored.system_prompt, builtInPrompt, organization?.system_prompt);
    // Set ⇒ the save drops the workflow's own voicemail block. The whole block,
    // never a leaf: without a provider in it the server puts the stored key back.
    const [pendingRevert, setPendingRevert] = useState(false);
    // Re-mounts the answer fields, which keep their own text or recording choice.
    const [reverts, setReverts] = useState(0);

    const revert = () => {
        const inherited = withDefaults(organization);
        setPendingRevert(true);
        setReverts((count) => count + 1);
        show(inherited);
        writePrompt(inherited.system_prompt || builtInPrompt);
    };

    // An edit cancels a pending revert. The block then stays stored with its own
    // key, so the box goes back to that one instead of the organization's.
    const edit = <T,>(setter: (value: T) => void) => (value: T) => {
        if (pendingRevert) setters.setApiKey(stored.api_key || "");
        setPendingRevert(false);
        setter(value);
    };

    const { enabled, useWorkflowLlm, provider, model, apiKey, answerSettings } = values;
    const patch: ConfigurationPatch = useMemo(() => {
        if (pendingRevert) return { set: [], unset: [VOICEMAIL_PATH] };
        const init = withDefaults(voicemailDetection);
        return voicemailPatch(init, {
            ...answerSettings,
            enabled,
            use_workflow_llm: useWorkflowLlm,
            provider,
            model,
            api_key: apiKey === (init.api_key || "") ? init.api_key : apiKey,
            system_prompt: nextPrompt,
        }, configuration.own);
    }, [pendingRevert, enabled, useWorkflowLlm, provider, model, apiKey, nextPrompt, answerSettings, voicemailDetection, configuration.own]);

    return {
        ...values,
        systemPrompt,
        // The organization's provider is offered too: going back shows it.
        storedProvider: provider === organization?.provider ? provider : stored.provider,
        setEnabled: edit(setters.setEnabled),
        setUseWorkflowLlm: edit(setters.setUseWorkflowLlm),
        setProvider: edit(setters.setProvider),
        setModel: edit(setters.setModel),
        setApiKey: edit(setters.setApiKey),
        setAnswerSettings: edit(setters.setAnswerSettings),
        setSystemPrompt: edit(writePrompt),
        settlePrompt,
        pendingRevert,
        reverts,
        revert,
        patch,
    };
}
