import {
    applyEdgeChanges,
    applyNodeChanges,
    OnConnect,
    OnEdgesChange,
    OnNodesChange,
    ReactFlowInstance,
} from "@xyflow/react";
import { EdgeChange, NodeChange } from "@xyflow/system";
import { useRouter } from "next/navigation";
import posthog from "posthog-js";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { useWorkflowStore } from "@/app/workflow/[workflowId]/stores/workflowStore";
import {
    createWorkflowRunApiV1WorkflowWorkflowIdRunsPost,
    getWorkflowConfigurationEffectiveDefaultsApiV1OrganizationsWorkflowConfigurationEffectiveDefaultsGet,
    getWorkflowEffectiveConfigurationApiV1WorkflowWorkflowIdConfigurationEffectiveGet,
    updateWorkflowApiV1WorkflowWorkflowIdPut,
    validateWorkflowApiV1WorkflowWorkflowIdValidatePost
} from "@/client";
import {
    CallDispositionOption,
    NodeSpec,
    TextChatInactivityTimeoutConstraints,
    WidgetTexts,
    WorkflowError,
} from "@/client/types.gen";
import { useNodeSpecs } from "@/components/flow/renderer";
import { FlowEdge, FlowNode, FlowNodeData, NodeType } from "@/components/flow/types";
import { PostHogEvent } from "@/constants/posthog-events";
import { detailFromError } from "@/lib/apiError";
import logger from '@/lib/logger';
import { getNextNodeId, getRandomId } from "@/lib/utils";
import {
    applyConfigurationPatch,
    type ConfigurationPatch,
    isPatchEmpty,
} from "@/lib/workflowConfigurationLeaves";
import { resolveWorkflowConfigurations, type WorkflowConfigurationState } from "@/types/workflow-configurations";

// Pull a WorkflowError[] out of any validate-shaped payload — works whether
// the body is the raw `{ is_valid, errors }` (validate success-with-errors)
// or wrapped as `{ detail: { is_valid, errors } }` (HTTPException body for
// validate's 422 and save's 409). Returns [] for any other shape so callers
// can tell "no structured errors in this response" from "valid".
function extractWorkflowErrors(payload: unknown): WorkflowError[] {
    if (!payload || typeof payload !== "object") return [];
    const p = payload as {
        is_valid?: boolean;
        errors?: WorkflowError[];
        detail?: { is_valid?: boolean; errors?: WorkflowError[] } | string;
    };
    if (p.is_valid === false && p.errors) return p.errors;
    if (typeof p.detail === "object" && p.detail?.errors) return p.detail.errors;
    return [];
}

// Build initial node data from spec defaults. Replaces the per-type
// hardcoded `getNewNode` switch — adding a new node type is now zero
// frontend code: declare the spec on the backend and the defaults flow
// through here.
function buildDataFromSpec(spec: NodeSpec): Record<string, unknown> {
    const data: Record<string, unknown> = {};
    for (const prop of spec.properties) {
        if (prop.default !== undefined && prop.default !== null) {
            data[prop.name] = prop.default;
        }
    }
    return data;
}

function buildNewNode(
    type: string,
    position: { x: number; y: number },
    existingNodes: FlowNode[],
    spec: NodeSpec,
): FlowNode {
    const data = buildDataFromSpec(spec) as Partial<FlowNodeData> & Record<string, unknown>;
    if (type === NodeType.START_CALL) data.is_start = true;
    if (type === NodeType.END_CALL) data.is_end = true;
    return {
        id: getNextNodeId(existingNodes),
        type,
        position,
        data: data as unknown as FlowNode["data"],
    };
}

// Look up the spec default for `allow_interrupt`. Used as a load-time
// fallback for older saved workflows whose nodes lack the field.
function specAllowInterrupt(
    type: string,
    bySpecName: Map<string, NodeSpec>,
): boolean | undefined {
    const prop = bySpecName.get(type)?.properties.find((p) => p.name === "allow_interrupt");
    return prop?.default as boolean | undefined;
}

/** The version a save landed in, from the update response. */
export type SavedVersion = { versionNumber?: number; versionStatus?: string };

interface UseWorkflowStateProps {
    editingDisabled?: boolean;
    /**
     * Called after a settings, variables or dictionary save with the version
     * it landed in: saving a published workflow turns it into a draft.
     */
    onVersionSaved?: (version: SavedVersion) => void;
    initialWorkflowName: string;
    workflowId: number;
    /**
     * How the agent was first created (builder | template | blank | unknown),
     * for analytics attribution on manual node edits. Immutable.
     */
    createdVia?: string | null;
    initialFlow?: {
        nodes: FlowNode[];
        edges: FlowEdge[];
        viewport: {
            x: number;
            y: number;
            zoom: number;
        };
    };
    initialTemplateContextVariables?: Record<string, string>;
    user: { id: string; email?: string } | null;
}

export const useWorkflowState = ({
    initialWorkflowName,
    workflowId,
    initialFlow,
    initialTemplateContextVariables,
    createdVia,
    user,
    onVersionSaved,
    editingDisabled = false,
}: UseWorkflowStateProps) => {
    const reportVersion = useCallback((data: { version_number?: number | null; version_status?: string | null } | undefined) => {
        if (!data || !onVersionSaved) return;
        onVersionSaved({ versionNumber: data.version_number ?? undefined, versionStatus: data.version_status ?? undefined });
    }, [onVersionSaved]);
    const router = useRouter();
    const rfInstance = useRef<ReactFlowInstance<FlowNode, FlowEdge> | null>(null);
    // Set ⇒ the configuration editor is blocked until reloadConfiguration succeeds.
    const [configurationLoadError, setConfigurationLoadError] = useState<string | null>(null);
    const [defaultCallDispositions, setDefaultCallDispositions] =
        useState<CallDispositionOption[]>([]);
    const [defaultAnswerClassifierPrompt, setDefaultAnswerClassifierPrompt] =
        useState<string>("");
    const [textChatInactivityTimeoutConstraints, setTextChatInactivityTimeoutConstraints] =
        useState<TextChatInactivityTimeoutConstraints | null>(null);
    const [widgetTextDefaults, setWidgetTextDefaults] = useState<WidgetTexts | null>(null);

    // Spec catalog. Workflow init waits on this to populate defaults; node
    // creation looks up per-type schemas through it.
    const { specs, bySpecName, loading: specsLoading } = useNodeSpecs();

    // Get state and actions from the store
    const {
        nodes,
        edges,
        workflowName,
        isDirty,
        isAddNodePanelOpen,
        workflowValidationErrors,
        templateContextVariables,
        initializeWorkflow,
        commitDeletion,
        setNodes,
        setEdges,
        setWorkflowName,
        setIsDirty,
        setIsAddNodePanelOpen,
        setWorkflowValidationErrors,
        setTemplateContextVariables,
        clearValidationErrors,
        markNodeAsInvalid,
        markEdgeAsInvalid,
        setRfInstance,
        setCreatedVia,
    } = useWorkflowStore();

    // Publish the immutable creation origin into the store so node-level
    // handlers can stamp workflow_origin on manual edit/delete analytics.
    useEffect(() => {
        setCreatedVia(createdVia ?? null);
    }, [createdVia, setCreatedVia]);

    // Get undo/redo functions from the store
    const undo = useWorkflowStore((state) => state.undo);
    const redo = useWorkflowStore((state) => state.redo);
    const canUndo = useWorkflowStore((state) => state.canUndo());
    const canRedo = useWorkflowStore((state) => state.canRedo());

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

    // Initialize the canvas on mount. Waits for the spec catalog so defaults
    // (allow_interrupt, prompt placeholders, etc.) come from one source; it
    // does not wait for the configuration layers, which load independently.
    useEffect(() => {
        if (specsLoading) return;

        const startSpec = bySpecName.get(NodeType.START_CALL);
        const fallbackStartNodes: FlowNode[] = startSpec
            ? [buildNewNode(NodeType.START_CALL, { x: 200, y: 200 }, [], startSpec)]
            : [];

        const initialNodes = initialFlow?.nodes?.length
            ? initialFlow.nodes.map((node) => {
                const fallbackAllowInterrupt = specAllowInterrupt(node.type, bySpecName) ?? false;
                return {
                    ...node,
                    data: {
                        ...node.data,
                        invalid: false,
                        allow_interrupt:
                            node.data.allow_interrupt !== undefined
                                ? node.data.allow_interrupt
                                : fallbackAllowInterrupt,
                    },
                };
            })
            : fallbackStartNodes;

        initializeWorkflow(
            workflowId,
            initialWorkflowName,
            initialNodes,
            initialFlow?.edges ?? [],
            initialTemplateContextVariables,
        );
    }, [workflowId, initialWorkflowName, initialFlow?.nodes, initialFlow?.edges, initialTemplateContextVariables, initializeWorkflow, specsLoading, bySpecName]);

    // Set up keyboard shortcuts for undo/redo
    useEffect(() => {
        const handleKeyDown = (e: KeyboardEvent) => {
            if (editingDisabled) return;
            // Check if we're in an input field
            const target = e.target as HTMLElement;
            if (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA') {
                return;
            }

            // Undo: Cmd/Ctrl + Z
            if ((e.metaKey || e.ctrlKey) && e.key === 'z' && !e.shiftKey) {
                e.preventDefault();
                if (canUndo) {
                    undo();
                }
            }
            // Redo: Cmd/Ctrl + Shift + Z or Cmd/Ctrl + Y
            else if (
                ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key === 'z') ||
                ((e.metaKey || e.ctrlKey) && e.key === 'y')
            ) {
                e.preventDefault();
                if (canRedo) {
                    redo();
                }
            }
        };

        window.addEventListener('keydown', handleKeyDown);
        return () => window.removeEventListener('keydown', handleKeyDown);
    }, [undo, redo, canUndo, canRedo, editingDisabled]);

    const handleNodeSelect = useCallback((nodeType: string) => {
        if (!rfInstance.current) return;

        const position = rfInstance.current.screenToFlowPosition({
            x: window.innerWidth / 2,
            y: window.innerHeight / 2,
        });

        const spec = bySpecName.get(nodeType);
        if (!spec) {
            logger.warn({ nodeType }, "No spec registered for node type — cannot add");
            return;
        }
        const newNode = {
            ...buildNewNode(nodeType, position, nodes, spec),
            selected: true, // Mark the new node as selected
        };

        // Deselect all existing nodes before adding the new one
        const currentNodes = rfInstance.current.getNodes();
        const deselectedNodes = currentNodes.map(node => ({ ...node, selected: false }));
        rfInstance.current.setNodes(deselectedNodes);

        // Use addNodes from ReactFlow instance
        rfInstance.current.addNodes([newNode]);
        posthog.capture(PostHogEvent.WORKFLOW_NODE_ADDED, {
            node_type: nodeType,
            workflow_id: workflowId,
            workflow_origin: createdVia ?? "unknown",
            source: "manual",
        });
        setIsAddNodePanelOpen(false);
    }, [nodes, setIsAddNodePanelOpen, bySpecName, createdVia, workflowId]);

    const handleNameChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        setWorkflowName(e.target.value);
        setIsDirty(true);
    };

    // Replace the canvas's validation state with `errors`. Always clears any
    // prior invalid markers first, so passing [] is the "workflow is now
    // valid" path.
    const applyWorkflowErrors = useCallback(
        (errors: WorkflowError[]) => {
            clearValidationErrors();
            errors.forEach((error) => {
                if (error.kind === "node" && error.id) {
                    markNodeAsInvalid(error.id, error.message);
                } else if (error.kind === "edge" && error.id) {
                    markEdgeAsInvalid(error.id, error.message);
                }
            });
            setWorkflowValidationErrors(errors);
        },
        [
            clearValidationErrors,
            markNodeAsInvalid,
            markEdgeAsInvalid,
            setWorkflowValidationErrors,
        ],
    );

    // Validate workflow function
    const validateWorkflow = useCallback(async () => {
        if (!user?.id) return;
        try {
            const response = await validateWorkflowApiV1WorkflowWorkflowIdValidatePost({
                path: {
                    workflow_id: workflowId,
                },
            });
            // 422 surfaces under response.error, 200 with is_valid=true under
            // response.data. extractWorkflowErrors normalises both — empty
            // list means "valid" and clears any stale highlights.
            applyWorkflowErrors(
                extractWorkflowErrors(response.error ?? response.data),
            );
        } catch (error: unknown) {
            logger.error(`Unexpected validation error: ${error}`);
        }
    }, [workflowId, user, applyWorkflowErrors]);

    // Save workflow function. Returns version info from the API response.
    const saveWorkflow = useCallback(async (updateWorkflowDefinition: boolean = true): Promise<SavedVersion | undefined> => {
        if (editingDisabled || !user?.id || !rfInstance.current) return;
        // Read nodes/edges from the Zustand store (synchronously up-to-date)
        // and viewport from the ReactFlow instance to build the flow object.
        // This avoids a race condition where rfInstance.toObject() may return
        // stale node data if React hasn't re-rendered yet after a store update.
        const { nodes: currentNodes, edges: currentEdges } = useWorkflowStore.getState();
        const nodeTypeCounts = new Map<string, number>();
        currentNodes.forEach((node) => {
            nodeTypeCounts.set(node.type, (nodeTypeCounts.get(node.type) ?? 0) + 1);
        });
        const maxInstanceViolation = specs.find((spec) => {
            const maxInstances = spec.graph_constraints?.max_instances;
            return (
                maxInstances !== undefined &&
                maxInstances !== null &&
                (nodeTypeCounts.get(spec.name) ?? 0) > maxInstances
            );
        });
        if (maxInstanceViolation) {
            toast.error(
                `${maxInstanceViolation.display_name} limit reached. Remove the extra node before saving.`,
            );
            return;
        }
        const viewport = rfInstance.current.getViewport();
        const flow = { nodes: currentNodes, edges: currentEdges, viewport };
        let result: SavedVersion | undefined;
        let saveSucceeded = false;
        try {
            const response = await updateWorkflowApiV1WorkflowWorkflowIdPut({
                path: {
                    workflow_id: workflowId,
                },
                body: {
                    name: workflowName,
                    workflow_definition: updateWorkflowDefinition ? flow : null,
                },
            });
            if (response.error) {
                // Backend rejected the save (e.g. 409 trigger-path conflict).
                // When it carries structured WorkflowError items, reuse the
                // validate pipeline so the offending node/edge gets
                // highlighted in-canvas. We only apply when there are
                // structured errors — a non-structured failure (network,
                // 500) shouldn't wipe the existing validation state.
                const workflowErrors = extractWorkflowErrors(response.error);
                if (workflowErrors.length > 0) {
                    applyWorkflowErrors(workflowErrors);
                }
                logger.error(`Error saving workflow: ${JSON.stringify(response.error)}`);
            } else {
                setIsDirty(false);
                if (response.data) {
                    // Reload server state into the canvas — the backend may
                    // have mutated the definition (e.g. minted a missing
                    // trigger_path) and is the source of truth post-save.
                    // Passing no `changes` arg skips history/dirty tracking.
                    const wf = response.data.workflow_definition as
                        | { nodes?: FlowNode[]; edges?: FlowEdge[] }
                        | undefined;
                    if (wf?.nodes) setNodes(wf.nodes);
                    if (wf?.edges) setEdges(wf.edges);
                    result = {
                        versionNumber: response.data.version_number ?? undefined,
                        versionStatus: response.data.version_status ?? undefined,
                    };
                    saveSucceeded = true;
                }
            }
        } catch (error) {
            logger.error(`Error saving workflow: ${error}`);
        }

        // Only run validate after a successful save — when save failed we've
        // already populated the validation state from the error response and
        // re-running validate would clear those errors (validate reads the
        // unchanged DB state, which won't surface the user's pending issue).
        if (saveSucceeded) {
            await validateWorkflow();
        }
        return result;
    }, [
        workflowId,
        workflowName,
        setIsDirty,
        setNodes,
        setEdges,
        user,
        validateWorkflow,
        editingDisabled,
        applyWorkflowErrors,
        specs,
    ]);

    // Set up keyboard shortcut for save (Cmd/Ctrl + S)
    useEffect(() => {
        const handleKeyDown = (e: KeyboardEvent) => {
            if ((e.metaKey || e.ctrlKey) && e.key === 's') {
                e.preventDefault();
                if (useWorkflowStore.getState().isDirty) {
                    saveWorkflow();
                }
            }
        };

        window.addEventListener('keydown', handleKeyDown);
        return () => window.removeEventListener('keydown', handleKeyDown);
    }, [saveWorkflow]);

    const onConnect: OnConnect = useCallback((connection) => {
        if (!rfInstance.current) return;

        // Use addEdges from ReactFlow instance
        rfInstance.current.addEdges([{
            ...connection,
            id: `${connection.source}-${connection.target}`,
            data: {
                label: '',
                condition: ''
            }
        }]);
    }, []);

    const onEdgesChange: OnEdgesChange = useCallback(
        (changes) => {
            const currentEdges = useWorkflowStore.getState().edges;
            const newEdges = applyEdgeChanges(changes, currentEdges) as FlowEdge[];
            // Cast changes to FlowEdge type - safe because setEdges only uses the type field
            // to determine history tracking, not the actual item data
            setEdges(newEdges, changes as EdgeChange<FlowEdge>[]);
        },
        [setEdges],
    );

    const onNodesChange: OnNodesChange = useCallback(
        (changes) => {
            const currentNodes = useWorkflowStore.getState().nodes;
            // Keyboard / canvas / multi-node deletes arrive here as 'remove'
            // changes (the per-node trash button uses the store directly and is
            // captured in GenericNode, so these paths don't double-count).
            for (const change of changes) {
                if (change.type === "remove") {
                    const removed = currentNodes.find(node => node.id === change.id);
                    posthog.capture(PostHogEvent.WORKFLOW_NODE_DELETED, {
                        node_type: removed?.type ?? "unknown",
                        workflow_id: workflowId,
                        workflow_origin: createdVia ?? "unknown",
                        source: "manual",
                    });
                }
            }
            const newNodes = applyNodeChanges(changes, currentNodes) as FlowNode[];
            // Cast changes to FlowNode type - safe because setNodes only uses the type field
            // to determine history tracking, not the actual item data
            setNodes(newNodes, changes as NodeChange<FlowNode>[]);
        },
        [setNodes, createdVia, workflowId],
    );

    const onDelete = useCallback(() => {
        commitDeletion();
    }, [commitDeletion]);

    const onRun = async (mode: string) => {
        if (!user?.id) return;
        const workflowRunName = `WR-${getRandomId()}`;
        const response = await createWorkflowRunApiV1WorkflowWorkflowIdRunsPost({
            path: {
                workflow_id: workflowId,
            },
            body: {
                mode,
                name: workflowRunName
            },
        });
        router.push(`/workflow/${workflowId}/run/${response.data?.id}`);
    };

    // Save template context variables
    const saveTemplateContextVariables = useCallback(async (variables: Record<string, string>) => {
        if (!user?.id) return;
        try {
            const response = await updateWorkflowApiV1WorkflowWorkflowIdPut({
                path: {
                    workflow_id: workflowId,
                },
                body: {
                    name: workflowName,
                    workflow_definition: null,
                    template_context_variables: variables,
                },
            });
            if (response.error) {
                throw new Error(
                    detailFromError(response.error, "Failed to save template variables"),
                );
            }
            setTemplateContextVariables(variables);
            reportVersion(response.data);
            logger.info('Template context variables saved successfully');
        } catch (error) {
            logger.error(`Error saving template context variables: ${error}`);
            throw error;
        }
    }, [workflowId, workflowName, user, setTemplateContextVariables, reportVersion]);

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

    // Name-only PUT: renaming never touches the configuration document.
    const renameWorkflow = useCallback(async (name: string) => {
        if (!user?.id) return;
        const response = await updateWorkflowApiV1WorkflowWorkflowIdPut({
            path: { workflow_id: workflowId },
            body: { name, workflow_definition: null },
        });
        if (response.error) {
            throw new Error(detailFromError(response.error, "Failed to rename workflow"));
        }
        useWorkflowStore.setState({ workflowName: name });
    }, [workflowId, user]);

    // Update rfInstance when it changes
    useEffect(() => {
        if (rfInstance.current) {
            setRfInstance(rfInstance.current);
        }
    }, [setRfInstance]);

    // Validate workflow on mount
    useEffect(() => {
        validateWorkflow();
    }, [validateWorkflow]);

    return {
        rfInstance,
        nodes,
        edges,
        isAddNodePanelOpen,
        workflowName,
        isDirty,
        workflowValidationErrors,
        templateContextVariables,
        configurationState,
        configurationLoadError,
        reloadConfiguration,
        defaultCallDispositions,
        defaultAnswerClassifierPrompt,
        textChatInactivityTimeoutConstraints,
        widgetTextDefaults,
        setNodes,
        setEdges,
        setIsDirty,
        setIsAddNodePanelOpen,
        handleNodeSelect,
        handleNameChange,
        saveWorkflow,
        onConnect,
        onEdgesChange,
        onNodesChange,
        onDelete,
        onRun,
        saveTemplateContextVariables,
        saveWorkflowConfigurations,
        saveDictionary,
        renameWorkflow,
        // Export undo/redo state
        undo,
        redo,
        canUndo,
        canRedo,
    };
};
