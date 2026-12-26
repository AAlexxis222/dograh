import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
    getEffective: vi.fn(),
    getOrgDefaults: vi.fn(),
    updateWorkflow: vi.fn(),
    validateWorkflow: vi.fn(),
    push: vi.fn(),
}));

vi.mock("@/client", () => ({
    getWorkflowEffectiveConfigurationApiV1WorkflowWorkflowIdConfigurationEffectiveGet: mocks.getEffective,
    getWorkflowConfigurationEffectiveDefaultsApiV1OrganizationsWorkflowConfigurationEffectiveDefaultsGet: mocks.getOrgDefaults,
    updateWorkflowApiV1WorkflowWorkflowIdPut: mocks.updateWorkflow,
    validateWorkflowApiV1WorkflowWorkflowIdValidatePost: mocks.validateWorkflow,
    createWorkflowRunApiV1WorkflowWorkflowIdRunsPost: vi.fn(),
}));
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: mocks.push }) }));
vi.mock("posthog-js", () => ({ default: { capture: vi.fn() } }));
vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }));
// Stable references: the canvas init effect depends on `bySpecName`, so a
// fresh Map per render would re-initialise the store on every render.
vi.mock("@/components/flow/renderer", () => {
    const nodeSpecs = { specs: [], bySpecName: new Map(), loading: false };
    return { useNodeSpecs: () => nodeSpecs };
});

import { useWorkflowStore } from "@/app/workflow/[workflowId]/stores/workflowStore";

import { useWorkflowState } from "./useWorkflowState";

const effectiveResponse = {
    effective: { max_call_duration: 600, dictionary: "house", ambient_noise_configuration: { enabled: false, volume: 0.3 } },
    own: { dictionary: "mine" },
    base: { max_call_duration: 600, dictionary: "house", ambient_noise_configuration: { enabled: false, volume: 0.3 } },
    warnings: [],
    definition_id: 7,
    definition_status: "draft",
};
const orgDefaultsResponse = {
    workflow_configurations: effectiveResponse.base,
    default_call_dispositions: [{ code: "house_code", description: "x" }],
    text_chat_inactivity_timeout_constraints: { default_seconds: 300, minimum_seconds: 60, maximum_seconds: 3600 },
    widget_text_defaults: {},
    llm: {}, tts: {}, stt: {}, warnings: [],
};

// Stable like the page's memoised `stableUser`: `user` is a dependency of the
// validate-on-mount effect, so a fresh object per render would loop it.
const user = { id: "u1" };

const renderState = (props: Partial<Parameters<typeof useWorkflowState>[0]> = {}) => renderHook(() => useWorkflowState({
    initialWorkflowName: "W",
    workflowId: 42,
    user,
    ...props,
}));

describe("useWorkflowState configuration provenance", () => {
    beforeEach(() => {
        useWorkflowStore.getState().clearStore();
        mocks.getEffective.mockReset().mockResolvedValue({ data: effectiveResponse });
        mocks.getOrgDefaults.mockReset().mockResolvedValue({ data: orgDefaultsResponse });
        mocks.updateWorkflow.mockReset().mockResolvedValue({ data: { name: "W" } });
        mocks.validateWorkflow.mockReset().mockResolvedValue({ data: { is_valid: true, errors: [] } });
    });

    it("loads effective/own/base from the per-workflow endpoint and the catalog from the org envelope", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        expect(result.current.configurationState?.own).toEqual({ dictionary: "mine" });
        expect(result.current.configurationState?.effective.max_call_duration).toBe(600);
        expect(result.current.defaultCallDispositions).toEqual([{ code: "house_code", description: "x" }]);
        expect(mocks.getEffective).toHaveBeenCalledWith({ path: { workflow_id: 42 } });
    });

    it("blocks the editor when either load fails, and recovers on reload", async () => {
        mocks.getEffective.mockResolvedValueOnce({ error: { detail: "boom" } });
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationLoadError).not.toBeNull());
        expect(result.current.configurationState).toBeNull();
        await act(() => result.current.reloadConfiguration());
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        expect(result.current.configurationLoadError).toBeNull();
    });

    it("saves own ∪ patch, never the effective document, and re-reads the layers", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        mocks.getEffective.mockResolvedValueOnce({
            data: { ...effectiveResponse, own: { dictionary: "mine", max_call_duration: 900 } },
        });
        await act(() => result.current.saveWorkflowConfigurations(
            { set: [{ path: ["max_call_duration"], value: 900 }], unset: [] },
        ));
        const body = mocks.updateWorkflow.mock.calls[0][0].body;
        expect(body.workflow_configurations).toEqual({ dictionary: "mine", max_call_duration: 900 });
        expect(body.workflow_configurations).not.toHaveProperty("ambient_noise_configuration");
        expect(body.name).toBeUndefined();
        expect(mocks.getEffective).toHaveBeenCalledTimes(2);
        expect(result.current.configurationState?.own).toEqual({ dictionary: "mine", max_call_duration: 900 });
    });

    it("returning a leaf to the base removes it from own and does not inject dictionary", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        await act(() => result.current.saveWorkflowConfigurations({ set: [], unset: [["dictionary"]] }));
        expect(mocks.updateWorkflow.mock.calls[0][0].body.workflow_configurations).toEqual({});
    });

    it("renames with a name-only PUT", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        await act(() => result.current.renameWorkflow("New"));
        const body = mocks.updateWorkflow.mock.calls[0][0].body;
        expect(body).toEqual({ name: "New", workflow_definition: null });
        expect(useWorkflowStore.getState().workflowName).toBe("New");
    });

    it("drops the previous document while a reload is in flight", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        let resolveLayers: (value: unknown) => void = () => {};
        mocks.getEffective.mockReturnValueOnce(new Promise((resolve) => { resolveLayers = resolve; }));
        act(() => { void result.current.reloadConfiguration(); });
        expect(result.current.configurationState).toBeNull();
        expect(result.current.configurationLoadError).toBeNull();
        await expect(result.current.saveWorkflowConfigurations({ set: [{ path: ["dictionary"], value: "x" }], unset: [] }))
            .rejects.toThrow(/not loaded/);
        await act(async () => { resolveLayers({ data: effectiveResponse }); });
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
    });

    it("keeps the current layers on screen while the re-read after a save is in flight", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        let resolveLayers: (value: unknown) => void = () => {};
        mocks.getEffective.mockReturnValueOnce(new Promise((resolve) => { resolveLayers = resolve; }));
        let saved: Promise<void> = Promise.resolve();
        await act(async () => {
            saved = result.current.saveWorkflowConfigurations(
                { set: [{ path: ["max_call_duration"], value: 900 }], unset: [] },
            );
        });
        // The PUT landed and the re-read is pending: the sections must stay
        // mounted, so unsaved edits in other sections are not discarded.
        expect(result.current.configurationState?.own).toEqual({ dictionary: "mine" });
        expect(result.current.configurationLoadError).toBeNull();
        await act(async () => {
            resolveLayers({
                data: { ...effectiveResponse, own: { dictionary: "mine", max_call_duration: 900 } },
            });
            await saved;
        });
        expect(result.current.configurationState?.own).toEqual({ dictionary: "mine", max_call_duration: 900 });
    });

    it("serializes overlapping saves so the second builds on the first", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        let resolveFirstPut: (value: unknown) => void = () => {};
        mocks.updateWorkflow.mockReturnValueOnce(new Promise((resolve) => { resolveFirstPut = resolve; }));
        mocks.getEffective.mockResolvedValueOnce({
            data: { ...effectiveResponse, own: { dictionary: "mine", max_call_duration: 900 } },
        });
        let first: Promise<void> = Promise.resolve();
        let second: Promise<void> = Promise.resolve();
        await act(async () => {
            first = result.current.saveWorkflowConfigurations(
                { set: [{ path: ["max_call_duration"], value: 900 }], unset: [] },
            );
            second = result.current.saveWorkflowConfigurations(
                { set: [{ path: ["dictionary"], value: "second" }], unset: [] },
            );
        });
        // The second save waits: its document must be built on the first result.
        expect(mocks.updateWorkflow).toHaveBeenCalledTimes(1);
        await act(async () => {
            resolveFirstPut({
                data: { name: "W", workflow_configurations: { dictionary: "mine", max_call_duration: 900 } },
            });
            await first;
            await second;
        });
        expect(mocks.updateWorkflow.mock.calls[1][0].body.workflow_configurations)
            .toEqual({ dictionary: "second", max_call_duration: 900 });
    });

    it("ignores a stale load that resolves after a later one", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        let resolveStale: (value: unknown) => void = () => {};
        mocks.getEffective.mockReturnValueOnce(new Promise((resolve) => { resolveStale = resolve; }));
        mocks.getEffective.mockResolvedValueOnce({ data: { ...effectiveResponse, own: { dictionary: "new" } } });
        act(() => { void result.current.reloadConfiguration(); });
        await act(() => result.current.reloadConfiguration());
        expect(result.current.configurationState?.own).toEqual({ dictionary: "new" });
        await act(async () => { resolveStale({ data: { ...effectiveResponse, own: { dictionary: "stale" } } }); });
        expect(result.current.configurationState?.own).toEqual({ dictionary: "new" });
        expect(result.current.configurationLoadError).toBeNull();
    });

    it("rejects when the re-read after a successful PUT fails", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        mocks.getEffective.mockResolvedValueOnce({ error: { detail: "boom" } });
        await act(() => expect(result.current.saveWorkflowConfigurations(
            { set: [{ path: ["max_call_duration"], value: 900 }], unset: [] },
        )).rejects.toThrow(/reloading/));
        expect(mocks.updateWorkflow).toHaveBeenCalledTimes(1);
        expect(result.current.configurationState).toBeNull();
        expect(result.current.configurationLoadError).not.toBeNull();
    });

    it("leaves own untouched when the PUT fails and does not block the next save", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        mocks.updateWorkflow.mockResolvedValueOnce({ error: { detail: "nope" } });
        await expect(result.current.saveWorkflowConfigurations(
            { set: [{ path: ["max_call_duration"], value: 900 }], unset: [] },
        )).rejects.toThrow(/nope/);
        expect(result.current.configurationState?.own).toEqual({ dictionary: "mine" });
        // The chain is not poisoned: the next save runs and builds on the same own.
        mocks.getEffective.mockResolvedValueOnce({
            data: { ...effectiveResponse, own: { dictionary: "second" } },
        });
        await act(() => result.current.saveWorkflowConfigurations(
            { set: [{ path: ["dictionary"], value: "second" }], unset: [] },
        ));
        expect(mocks.updateWorkflow.mock.calls[1][0].body.workflow_configurations)
            .toEqual({ dictionary: "second" });
        expect(result.current.configurationState?.own).toEqual({ dictionary: "second" });
    });

    it("sends a name-only body when the patch is empty and only the name changed", async () => {
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        await act(() => result.current.saveWorkflowConfigurations({ set: [], unset: [] }, "Renamed"));
        expect(mocks.updateWorkflow.mock.calls[0][0].body)
            .toEqual({ name: "Renamed", workflow_definition: null });
        expect(useWorkflowStore.getState().workflowName).toBe("Renamed");
    });

    it("saves the dictionary as the only new leaf, and reports the version it landed in", async () => {
        const onVersionSaved = vi.fn();
        mocks.getEffective.mockResolvedValue({ data: { ...effectiveResponse, own: { max_call_duration: 900 } } });
        mocks.updateWorkflow.mockResolvedValue({ data: { name: "W", version_number: 4, version_status: "draft" } });
        const { result } = renderState({ onVersionSaved });
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        await act(() => result.current.saveDictionary("net metering"));
        expect(mocks.updateWorkflow.mock.calls[0][0].body.workflow_configurations)
            .toEqual({ max_call_duration: 900, dictionary: "net metering" });
        expect(onVersionSaved).toHaveBeenCalledExactlyOnceWith({ versionNumber: 4, versionStatus: "draft" });
    });

    // The model view sends a waiting edit as it unmounts, while the next editor
    // is already resetting its own layers.
    it("builds a save issued on leaving on this workflow's leaves, not on the next editor's", async () => {
        const first = renderState();
        await waitFor(() => expect(first.result.current.configurationState).not.toBeNull());
        mocks.getEffective.mockResolvedValue({ data: { ...effectiveResponse, own: { dictionary: "other workflow" } } });
        const { saveWorkflowConfigurations } = first.result.current;
        first.unmount();
        const next = renderState({ workflowId: 43 });
        await act(() => saveWorkflowConfigurations({ set: [{ path: ["max_call_duration"], value: 900 }], unset: [] }, "W"));
        expect(mocks.updateWorkflow).toHaveBeenCalledOnce();
        expect(mocks.updateWorkflow.mock.calls[0][0]).toMatchObject({
            path: { workflow_id: 42 },
            body: { workflow_configurations: { dictionary: "mine", max_call_duration: 900 } },
        });
        expect(next.result.current.configurationState?.own).toEqual({ dictionary: "other workflow" });
    });

    it("a save that answers after its editor was left keeps the name of the workflow now open", async () => {
        const first = renderState({ initialWorkflowName: "Agent A" });
        await waitFor(() => expect(first.result.current.configurationState).not.toBeNull());
        let answer: (value: unknown) => void = () => {};
        mocks.updateWorkflow.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
        const saved = first.result.current.saveWorkflowConfigurations(
            { set: [{ path: ["max_call_duration"], value: 900 }], unset: [] }, "Agent A",
        );
        first.unmount();
        const next = renderState({ workflowId: 43, initialWorkflowName: "Agent B" });
        await waitFor(() => expect(next.result.current.configurationState).not.toBeNull());
        await act(async () => { answer({ data: { name: "Agent A" } }); await saved; });
        expect(next.result.current.workflowName).toBe("Agent B");
        await act(() => next.result.current.saveDictionary("net metering"));
        const { path, body } = mocks.updateWorkflow.mock.lastCall![0];
        expect(path.workflow_id).toBe(43);
        expect([undefined, "Agent B"]).toContain(body.name);
    });

    it("sends no name with a save that did not edit it, so a rename made meanwhile stays", async () => {
        const { result } = renderState({ initialWorkflowName: "Old" });
        await waitFor(() => expect(result.current.configurationState).not.toBeNull());
        result.current.rfInstance.current = { getViewport: () => ({ x: 0, y: 0, zoom: 1 }) } as never;
        let answer: (value: unknown) => void = () => {};
        mocks.updateWorkflow.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
        let saved: Promise<void> = Promise.resolve();
        await act(async () => { saved = result.current.saveDictionary("net metering"); });
        await act(() => result.current.renameWorkflow("New"));
        await act(async () => { answer({ data: { name: "New" } }); await saved; });
        await act(() => result.current.saveTemplateContextVariables({ customer: "Ada" }));
        await act(async () => { await result.current.saveWorkflow(); });
        expect(mocks.updateWorkflow.mock.calls.map(([{ body }]) => body.name)).toEqual([undefined, "New", undefined, undefined]);
        expect(result.current.workflowName).toBe("New");
    });

    it.each(["canvas", "variables"])("a %s save that answers after its editor was left writes nothing into the next one", async (kind) => {
        const first = renderState({ initialTemplateContextVariables: { customer: "Ada" } });
        await waitFor(() => expect(first.result.current.configurationState).not.toBeNull());
        first.result.current.rfInstance.current = { getViewport: () => ({ x: 0, y: 0, zoom: 1 }) } as never;
        let answer: (value: unknown) => void = () => {};
        mocks.updateWorkflow.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
        const saved = kind === "canvas"
            ? first.result.current.saveWorkflow()
            : first.result.current.saveTemplateContextVariables({ customer: "Eve" });
        first.unmount();
        const variables = { plan: "gold" };
        const next = renderState({ workflowId: 43, initialTemplateContextVariables: variables });
        await act(async () => {
            answer({ data: { workflow_definition: { nodes: [{ id: "of-42", data: {} }], edges: [] } } });
            await saved;
        });
        expect(next.result.current.nodes).toEqual([]);
        expect(next.result.current.templateContextVariables).toEqual(variables);
    });

    it("a validation that answers after its editor was left marks nothing in the next one", async () => {
        let answer: (value: unknown) => void = () => {};
        mocks.validateWorkflow.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
        const first = renderState();
        await waitFor(() => expect(first.result.current.configurationState).not.toBeNull());
        first.unmount();
        const next = renderState({ workflowId: 43 });
        await waitFor(() => expect(next.result.current.configurationState).not.toBeNull());
        await act(async () => {
            answer({ error: { detail: { is_valid: false, errors: [{ kind: "workflow", id: null, field: null, message: "No end node" }] } } });
        });
        expect(next.result.current.workflowValidationErrors).toEqual([]);
    });

    it("refuses to save before the layers are loaded", async () => {
        mocks.getEffective.mockResolvedValueOnce({ error: { detail: "boom" } });
        const { result } = renderState();
        await waitFor(() => expect(result.current.configurationLoadError).not.toBeNull());
        await expect(result.current.saveWorkflowConfigurations({ set: [{ path: ["dictionary"], value: "x" }], unset: [] }))
            .rejects.toThrow(/not loaded/);
        expect(mocks.updateWorkflow).not.toHaveBeenCalled();
    });
});
