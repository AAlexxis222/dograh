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
 * settings read, loaded on mount and again on request.
 */
const useConfigurationLayers = (workflowId: number) => {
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
    // Returns false when this call observed a failure;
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
        // Block the editor only when nothing is loaded: the re-read after a save
        // that fails leaves the sections open with what they have.
        const fail = (message: string) => {
            if (!latestConfiguration.current) setConfigurationLoadError(message);
            return false;
        };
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
                return fail(detailFromError(layers.error, "Failed to load workflow configuration"));
            }
            if (envelope.error || !envelope.data) {
                return fail(detailFromError(envelope.error, "Failed to load organization defaults"));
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
            return fail(String(error));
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

    return {
        /** What the settings render. */
        loaded: {
            configurationState,
            configurationLoadError,
            reloadConfiguration,
            defaultCallDispositions,
            defaultAnswerClassifierPrompt,
            textChatInactivityTimeoutConstraints,
            widgetTextDefaults,
        },
        latestConfiguration,
        loadConfiguration,
    };
};

/**
 * The configuration layers with the queue that saves them sparsely. Independent
 * of the canvas: useWorkflowState spreads the result into its own.
 */
export const useWorkflowConfiguration = ({ workflowId, user, reportVersion }: UseWorkflowConfigurationProps) => {
    const { loaded, latestConfiguration, loadConfiguration } = useConfigurationLayers(workflowId);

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
            const nextOwn = applyConfigurationPatch(current.own, patch);
            try {
                const response = await updateWorkflowApiV1WorkflowWorkflowIdPut({
                    path: {
                        workflow_id: workflowId,
                    },
                    body: {
                        // Only a name the user typed in the form that saves: any other
                        // copy may be older than a rename made meanwhile.
                        name: newWorkflowName,
                        workflow_definition: null,
                        // Only what the workflow owns: inherited leaves stay absent (sparse save).
                        ...(isPatchEmpty(patch) ? {} : { workflow_configurations: nextOwn }),
                    },
                });

                if (response.error) {
                    throw new Error(detailFromError(response.error, "Failed to save workflow configurations"));
                }

                // The next save builds on what landed, also when the re-read below fails.
                if (latestConfiguration.current === current) {
                    latestConfiguration.current = { ...current, own: nextOwn };
                }
                reportVersion(response.data);
                if (newWorkflowName !== undefined) {
                    useWorkflowStore.getState().applySavedName(workflowId, newWorkflowName);
                }
                // Re-read the layers: the API is the only merger, so `effective`
                // and provenance come back from it rather than being recomputed here.
                // The write already landed; a failed re-read must not read as success
                // while the sections show the values from before it.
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
    }, [workflowId, user, latestConfiguration, loadConfiguration, reportVersion]);

    // `undefined` stops storing it, so the workflow follows the organization's again.
    const saveDictionary = useCallback((dictionary: string | undefined) => saveWorkflowConfigurations(
        dictionary === undefined
            ? { set: [], unset: [["dictionary"]] }
            : { set: [{ path: ["dictionary"], value: dictionary }], unset: [] },
    ), [saveWorkflowConfigurations]);

    return { ...loaded, saveWorkflowConfigurations, saveDictionary };
};
