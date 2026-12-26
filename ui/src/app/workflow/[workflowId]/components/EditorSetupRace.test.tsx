import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { UnsavedChangesProvider } from "@/context/UnsavedChangesContext";

import { useWorkflowState } from "../hooks/useWorkflowState";
import { useWorkflowStore } from "../stores/workflowStore";
import { EditorSetup, type EditorView } from "./EditorSetup";

// The real editor views on the real state hook, with only the network and the
// parts of other features replaced.
const mocks = vi.hoisted(() => ({
    update: vi.fn(),
    specs: { specs: [] as never[], bySpecName: new Map<string, never>(), loading: true },
    layers: {
        effective: {
            max_call_duration: 600, ambient_noise_configuration: { enabled: false, volume: 0.3 },
            call_dispositions: [], external_pbx_field_mappings: [], external_pbx_lead_headers: [],
        },
        own: {}, base: {}, warnings: [],
    },
}));
vi.mock("@/client", async (original) => ({
    ...(await original<object>()),
    getWorkflowEffectiveConfigurationApiV1WorkflowWorkflowIdConfigurationEffectiveGet: vi.fn(async () => ({ data: mocks.layers })),
    getWorkflowConfigurationEffectiveDefaultsApiV1OrganizationsWorkflowConfigurationEffectiveDefaultsGet: vi.fn(async () => ({
        data: { default_call_dispositions: [], text_chat_inactivity_timeout_constraints: null, widget_text_defaults: null },
    })),
    updateWorkflowApiV1WorkflowWorkflowIdPut: mocks.update,
    validateWorkflowApiV1WorkflowWorkflowIdValidatePost: vi.fn(async () => ({ data: { is_valid: true, errors: [] } })),
}));
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("@/components/flow/renderer", () => ({ useNodeSpecs: () => mocks.specs }));
vi.mock("@/context/OrgConfigContext", () => ({ useOrgConfig: () => ({ externalPbxIntegrationsEnabled: false }) }));
vi.mock("@/components/workflow-builder/WorkflowBuilder", () => ({ WorkflowBuilder: () => null }));
vi.mock("@/components/model-connections/useWorkflowModelOverride", () => ({
    useWorkflowModelOverride: () => ({ summary: "", dirty: false, pendingSave: false }),
}));
vi.mock("@/components/model-connections/WorkflowModelPicker", () => ({ WorkflowModelPicker: () => null }));
vi.mock("../settings/components/PromptCachingSection", () => ({ PromptCachingSection: () => null }));
vi.mock("./EmbedDialog", () => ({ EmbedDialog: () => null }));
vi.stubGlobal("IntersectionObserver", class { observe() {} disconnect() {} });

const user = { id: "u" };
const flow = { nodes: [], edges: [], viewport: { x: 0, y: 0, zoom: 0 } };
const stored = { customer: "Ada", city: "Madrid" };

function Editor({ view }: { view: EditorView }) {
    const state = useWorkflowState({
        initialWorkflowName: "Clinic bot", workflowId: 7, initialFlow: flow, initialTemplateContextVariables: stored, user,
    });
    return <UnsavedChangesProvider>
        <EditorSetup view={view} onViewChange={() => {}} workflowId={7} {...state} nodes={[]} />
    </UnsavedChangesProvider>;
}

/** Opens a view with the node-type catalog answering before or after the configuration layers. */
async function open(view: EditorView, label: string, catalogFirst: boolean) {
    mocks.specs = { ...mocks.specs, loading: !catalogFirst };
    const { rerender } = render(<Editor view={view} />);
    await act(async () => {});
    mocks.specs = { ...mocks.specs, loading: false };
    await act(async () => { rerender(<Editor view={view} />); });
    await waitFor(() => screen.getByLabelText(label));
}

const click = (target: HTMLElement) => act(async () => { fireEvent.click(target); });
const lastSave = () => mocks.update.mock.calls.at(-1)?.[0].body;

beforeEach(() => {
    useWorkflowStore.getState().clearStore();
    mocks.update.mockReset().mockResolvedValue({ data: {} });
});
afterEach(cleanup);

describe.each([true, false])("with the node catalog answering first: %s", (catalogFirst) => {
    it("adding a variable keeps the stored ones", async () => {
        await open("variables", "Key", catalogFirst);
        fireEvent.change(screen.getByLabelText("Key"), { target: { value: "plan" } });
        fireEvent.change(screen.getByLabelText("Value"), { target: { value: "gold" } });
        await click(screen.getByText("Save Variables"));
        expect(lastSave().template_context_variables).toEqual({ ...stored, plan: "gold" });
    });

    it("saving General keeps the agent name", async () => {
        await open("settings", "Agent Name", catalogFirst);
        expect((screen.getByLabelText("Agent Name") as HTMLInputElement).value).toBe("Clinic bot");
        await click(screen.getByLabelText("Use Ambient Noise"));
        await click(screen.getByText("Save General Settings"));
        expect([undefined, "Clinic bot"]).toContain(lastSave().name);
    });
});
