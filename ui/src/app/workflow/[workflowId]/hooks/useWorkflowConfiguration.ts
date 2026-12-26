import { useCallback, useEffect, useRef, useState } from "react";

import { useWorkflowStore } from "@/app/workflow/[workflowId]/stores/workflowStore";
import {
    getWorkflowConfigurationEffectiveDefaultsApiV1OrganizationsWorkflowConfigurationEffectiveDefaultsGet,
    getWorkflowEffectiveConfigurationApiV1WorkflowWorkflowIdConfigurationEffectiveGet,
    updateWorkflowApiV1WorkflowWorkflowIdPut,
} from "@/client";
import type {
    CallDispositionOption,
    TextChatInactivityTimeoutConstraints,
    WidgetTexts,
    WorkflowResponse,
} from "@/client/types.gen";
import { detailFromError } from "@/lib/apiError";
import logger from "@/lib/logger";
import {
    applyConfigurationPatch,
    type ConfigurationPatch,
    isPatchEmpty,
} from "@/lib/workflowConfigurationLeaves";
import { resolveWorkflowConfigurations, type WorkflowConfigurationState } from "@/types/workflow-configurations";

interface UseWorkflowConfigurationProps {
    workflowId: number;
    user: { id: string } | null;
    /** Called with the update response of a save that landed. */
    reportVersion: (data: WorkflowResponse | undefined) => void;
}

/**
 * The workflow's configuration layers and the organization envelope the
 * settings read, with the queue that saves them sparsely. Independent of the
 * canvas: useWorkflowState spreads the result into its own.
 */
export const useWorkflowConfiguration = ({ workflowId, user, reportVersion }: UseWorkflowConfigurationProps) => {
    // Set ⇒ the configuration editor is blocked until reloadConfiguration succeeds.
    const [configurationLoadError, setConfigurationLoadError] = useState<string | null>(null);
    const [defaultCallDispositions, setDefaultCallDispositions] =
        useState<CallDispositionOption[]>([]);
    const [defaultAnswerClassifierPrompt, setDefaultAnswerClassifierPrompt] =
        useState<string>("");
    const [textChatInactivityTimeoutConstraints, setTextChatInactivityTimeoutConstraints] =
        useState<TextChatInactivityTimeoutConstraints | null>(null);
    const [widgetTextDefaults, setWidgetTextDefaults] = useState<WidgetTexts | null>(null);

    // The layers belong to this instance, not to the module-global store: a
    // save issued on leaving the editor (a waiting model edit) runs while the
    // next editor is already loading its own, and must still be built on this
    // workflow's leaves. The ref is what saves read; the state is what renders.
    const [configurationState, setConfigurationState] = useState<WorkflowConfigurationState | null>(null);
    const latestConfiguration = useRef<WorkflowConfigurationState | null>(null);
    const applyConfiguration = useCallback((next: WorkflowConfigurationState | null) => {
        latestConfiguration.current = next;
        setConfigurationState(next);
    }, []);

    // Load sequence: loads can overlap (mount, reloadConfiguration, the re-read
    // after a save), so only the latest call may write its outcome; earlier
    // ones become no-ops when they resolve.
    const loadSeq = useRef(0);

    // Load the three configuration layers for this workflow plus the
    // organization envelope (dispositions catalog, widget text defaults,
    // text-chat constraints). Both must succeed for the editor to unblock.
    // Returns false when this call observed a failure and blocked the editor;
    // a superseded call returns true because the newer load owns the outcome.
    // `reset` drops the current document before fetching: right for a mount or
    // a workflow change, wrong for the re-read after a save, which must leave
    // the editor mounted so unsaved edits in other sections survive.
    const loadConfiguration = useCallback(async ({ reset }: { reset: boolean }): Promise<boolean> => {
        const seq = ++loadSeq.current;
        // A save issued while a resetting load is in flight (e.g. right after
        // switching workflows) must throw "not loaded" rather than PUT the
        // prior workflow's own leaves.
        if (reset) {
            applyConfiguration(null);
            setConfigurationLoadError(null);
        }
        // Total: a throw resolves to `false` through the same seq guard as an
        // `{error}` result, so callers never have to catch this.
        try {
            const [layers, envelope] = await Promise.all([
                getWorkflowEffectiveConfigurationApiV1WorkflowWorkflowIdConfigurationEffectiveGet({
                    path: { workflow_id: workflowId },
                }),
                getWorkflowConfigurationEffectiveDefaultsApiV1OrganizationsWorkflowConfigurationEffectiveDefaultsGet(),
            ]);
            if (seq !== loadSeq.current) return true;
            if (layers.error || !layers.data) {
                applyConfiguration(null);
                setConfigurationLoadError(detailFromError(layers.error, "Failed to load workflow configuration"));
                return false;
            }
            if (envelope.error || !envelope.data) {
                applyConfiguration(null);
                setConfigurationLoadError(detailFromError(envelope.error, "Failed to load organization defaults"));
                return false;
            }
            applyConfiguration(resolveWorkflowConfigurations(layers.data));
            setDefaultCallDispositions(envelope.data.default_call_dispositions ?? []);
            setDefaultAnswerClassifierPrompt(envelope.data.default_answer_classifier_prompt ?? "");
            setTextChatInactivityTimeoutConstraints(envelope.data.text_chat_inactivity_timeout_constraints);
            setWidgetTextDefaults(envelope.data.widget_text_defaults);
            // Counts only, never the document.
            if (layers.data.warnings?.length) {
                logger.warn(`Workflow configuration warnings: ${layers.data.warnings.length}`);
            }
            return true;
        } catch (error) {
            if (seq !== loadSeq.current) return true;
            applyConfiguration(null);
            setConfigurationLoadError(String(error));
            return false;
        }
    }, [workflowId, applyConfiguration]);

    // Retry from the blocked editor: nothing is on screen to preserve.
    const reloadConfiguration = useCallback(
        () => loadConfiguration({ reset: true }),
        [loadConfiguration],
    );

    useEffect(() => {
        void loadConfiguration({ reset: true });
    }, [loadConfiguration]);

    // Saves run back to back. Sections save independently, and the PUT carries
    // the whole stored document, so a save that started from the `own` of a
    // still-unfinished save would drop the other section's leaves. Each save
    // waits for the previous one to settle before it reads `own`.
    const saveChain = useRef<Promise<void>>(Promise.resolve());

    // Save workflow configurations as a sparse document: the PUT carries
    // own ∪ patch only, so leaves the workflow inherits from the organization
    // stay absent and keep following the cascade. The materialised
    // `effective` document is never sent.
    const saveWorkflowConfigurations = useCallback((patch: ConfigurationPatch, newWorkflowName?: string) => {
        if (!user?.id) return Promise.resolve();
        const previous = saveChain.current;
        const run = (async () => {
            // Never rejects: the chain link below swallows failures, so one
            // failed save does not block the next one.
            await previous;
            const current = latestConfiguration.current;
            if (!current) {
                throw new Error("Workflow configuration not loaded; reload the page before saving");
            }
            const name = newWorkflowName ?? useWorkflowStore.getState().workflowName;
            const nextOwn = applyConfigurationPatch(current.own, patch);
            try {
                const response = await updateWorkflowApiV1WorkflowWorkflowIdPut({
                    path: {
                        workflow_id: workflowId,
                    },
                    body: {
                        name,
                        workflow_definition: null,
                        // Only what the workflow owns: inherited leaves stay absent (sparse save).
                        ...(isPatchEmpty(patch) ? {} : { workflow_configurations: nextOwn }),
                    },
                });

                if (response.error) {
                    const detail = (response.error as { detail?: unknown }).detail;
                    let msg = 'Failed to save workflow configurations';
                    if (typeof detail === 'string') {
                        msg = detail;
                    } else if (Array.isArray(detail)) {
                        msg = detail
                            .map((e: { model?: string; message?: string; msg?: string }) =>
                                e.model && e.message ? `${e.model}: ${e.message}` : (e.msg || JSON.stringify(e))
                            )
                            .join('\n');
                    }
                    throw new Error(msg);
                }

                reportVersion(response.data);
                // Set name directly in the store to avoid setWorkflowName which marks isDirty: true
                useWorkflowStore.setState({ workflowName: name });
                // Re-read the layers: the API is the only merger, so `effective`
                // and provenance come back from it rather than being recomputed here.
                // The write already landed; a failed re-read must not read as success
                // while the editor is blocked.
                // Keep the current layers on screen while the re-read is in
                // flight: sections stay mounted, so unsaved edits elsewhere live.
                if (!(await loadConfiguration({ reset: false }))) {
                    throw new Error("Saved, but reloading the configuration failed; reload the page");
                }
                logger.info('Workflow configurations saved successfully');
            } catch (error) {
                logger.error(`Error saving workflow configurations: ${error}`);
                throw error;
            }
        })();
        // The chain link never rejects; the caller still gets `run` and owns its failure.
        saveChain.current = run.catch(() => {});
        return run;
    }, [workflowId, user, loadConfiguration, reportVersion]);

    const saveDictionary = useCallback((dictionary: string) => saveWorkflowConfigurations(
        { set: [{ path: ["dictionary"], value: dictionary }], unset: [] },
    ), [saveWorkflowConfigurations]);

    return {
        configurationState,
        configurationLoadError,
        reloadConfiguration,
        defaultCallDispositions,
        defaultAnswerClassifierPrompt,
        textChatInactivityTimeoutConstraints,
        widgetTextDefaults,
        saveWorkflowConfigurations,
        saveDictionary,
    };
};
