import { useEffect, useMemo, useState } from "react";

import { SavedNotReloadedError } from "@/lib/apiError";
import type { ConfigurationPatch, LeafPath } from "@/lib/workflowConfigurationLeaves";
import {
    DEFAULT_VOICEMAIL_DETECTION_CONFIGURATION,
    type VoicemailDetectionConfiguration,
    type WorkflowConfigurationState,
} from "@/types/workflow-configurations";

import { readAnswerSupervisorSettings } from "../../components/AnswerSupervisorFields";
import { classifierPromptToStore, DEFAULT_CLASSIFIER_MODEL, DEFAULT_CLASSIFIER_PROVIDER, VOICEMAIL_ROOT, voicemailPatch } from "./voicemailLeaves";

export const VOICEMAIL_PATH: LeafPath = [VOICEMAIL_ROOT];

/** A stored block as the form shows it. */
const withDefaults = (block: Partial<VoicemailDetectionConfiguration> | undefined): VoicemailDetectionConfiguration => ({
    ...DEFAULT_VOICEMAIL_DETECTION_CONFIGURATION,
    ...block,
});

/** A block as the controls of the form hold it; the classifier instructions have their own hook. */
const readFields = (block: VoicemailDetectionConfiguration) => ({
    enabled: block.enabled,
    useWorkflowLlm: block.use_workflow_llm,
    provider: block.provider || DEFAULT_CLASSIFIER_PROVIDER,
    model: block.model || DEFAULT_CLASSIFIER_MODEL,
    apiKey: block.api_key || "",
    answerSettings: readAnswerSupervisorSettings(block),
});

type VoicemailFields = ReturnType<typeof readFields>;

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
        /** Drops an unsaved edit of the box. */
        resetPrompt: () => {
            setSystemPrompt(savedPrompt || builtIn);
            setPromptEdited(false);
        },
    };
}

/** The voicemail form: its controls, the way back to the organization's block and what a save sends. */
export function useVoicemailForm(configuration: WorkflowConfigurationState, builtInPrompt: string) {
    const voicemailDetection = configuration.effective.voicemail_detection;
    const organization = configuration.base.voicemail_detection;
    const stored = withDefaults(voicemailDetection);
    const [fields, setFields] = useState(() => readFields(stored));
    const { systemPrompt, nextPrompt, writePrompt, settlePrompt, resetPrompt } = useClassifierPrompt(stored.system_prompt, builtInPrompt, organization?.system_prompt);
    // Set ⇒ the form shows the organization's block and the save drops the
    // workflow's own. The whole block, never a leaf: it has one key and one
    // provider, and the server deletes a stored key whose provider changes.
    const [pendingRevert, setPendingRevert] = useState(false);
    // The layers on screen when a save landed and could not be read back: what
    // the workflow stores is no longer in them.
    const [outdated, setOutdated] = useState<WorkflowConfigurationState>();

    const keepOwn = () => {
        setPendingRevert(false);
        setFields(readFields(stored));
        resetPrompt();
    };

    const edit = <K extends keyof VoicemailFields>(field: K) => (value: VoicemailFields[K]) =>
        setFields((current) => ({ ...current, [field]: value }));

    const patch: ConfigurationPatch = useMemo(() => {
        if (pendingRevert) return { set: [], unset: [VOICEMAIL_PATH] };
        const init = withDefaults(voicemailDetection);
        return voicemailPatch(init, {
            ...fields.answerSettings,
            enabled: fields.enabled,
            use_workflow_llm: fields.useWorkflowLlm,
            provider: fields.provider,
            model: fields.model,
            api_key: fields.apiKey === (init.api_key || "") ? init.api_key : fields.apiKey,
            system_prompt: nextPrompt,
        }, configuration.own);
    }, [pendingRevert, fields, nextPrompt, voicemailDetection, configuration.own]);

    const inherited = withDefaults(organization);
    const shown = pendingRevert
        ? { ...readFields(inherited), systemPrompt: inherited.system_prompt || builtInPrompt, storedProvider: inherited.provider }
        : { ...fields, systemPrompt, storedProvider: stored.provider };

    return {
        ...shown,
        setEnabled: edit("enabled"),
        setUseWorkflowLlm: edit("useWorkflowLlm"),
        setProvider: edit("provider"),
        setModel: edit("model"),
        setApiKey: edit("apiKey"),
        setAnswerSettings: edit("answerSettings"),
        setSystemPrompt: writePrompt,
        settlePrompt,
        pendingRevert,
        revert: () => setPendingRevert(true),
        /** Drops the way back; absent once the block it would put back is not the one stored. */
        keepOwn: pendingRevert && outdated !== configuration ? keepOwn : undefined,
        saveFailed: (error: unknown) => {
            if (error instanceof SavedNotReloadedError) setOutdated(configuration);
        },
        patch,
    };
}
