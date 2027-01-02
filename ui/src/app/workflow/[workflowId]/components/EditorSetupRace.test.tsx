import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { UnsavedChangesProvider } from "@/context/UnsavedChangesContext";
import { createUuid } from "@/lib/uuid";

import { useWorkflowState } from "../hooks/useWorkflowState";
import { useWorkflowStore } from "../stores/workflowStore";
import { EditorSetup, type EditorView } from "./EditorSetup";

// The real editor views on the real state hook, with only the network and the
// parts of other features replaced.
const mocks = vi.hoisted(() => ({
    update: vi.fn(),
    getEffective: vi.fn(),
    uploadUrl: vi.fn(),
    specs: { specs: [] as never[], bySpecName: new Map<string, never>(), loading: true },
    layers: {
        effective: {
            max_call_duration: 600, ambient_noise_configuration: { enabled: false, volume: 0.3 },
            turn_start_strategy: "default", transcript_configuration: { include_end_timestamps: false },
            call_dispositions: [], external_pbx_field_mappings: [], external_pbx_lead_headers: [],
        },
        own: {}, base: {}, warnings: [],
    },
}));
vi.mock("@/client", async (original) => ({
    ...(await original<object>()),
    getWorkflowEffectiveConfigurationApiV1WorkflowWorkflowIdConfigurationEffectiveGet: mocks.getEffective,
    getWorkflowConfigurationEffectiveDefaultsApiV1OrganizationsWorkflowConfigurationEffectiveDefaultsGet: vi.fn(async () => ({
        data: { default_call_dispositions: [], text_chat_inactivity_timeout_constraints: null, widget_text_defaults: null },
    })),
    updateWorkflowApiV1WorkflowWorkflowIdPut: mocks.update,
    validateWorkflowApiV1WorkflowWorkflowIdValidatePost: vi.fn(async () => ({ data: { is_valid: true, errors: [] } })),
}));
vi.mock("@/client/sdk.gen", async (original) => ({
    ...(await original<object>()),
    getAmbientNoiseUploadUrlApiV1WorkflowAmbientNoiseUploadUrlPost: mocks.uploadUrl,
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
vi.stubGlobal("fetch", async () => ({ ok: true })); // the upload to storage

const user = { id: "u" };
const flow = { nodes: [], edges: [], viewport: { x: 0, y: 0, zoom: 0 } };
const stored = { customer: "Ada", city: "Madrid" };

function Editor({ view }: { view: EditorView }) {
    const { renameWorkflow, ...state } = useWorkflowState({
        initialWorkflowName: "Clinic bot", workflowId: 7, initialFlow: flow, initialTemplateContextVariables: stored, user,
    });
    return <UnsavedChangesProvider>
        <button onClick={() => void renameWorkflow("Dental bot")}>Rename in the header</button>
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
const nameField = () => screen.getByLabelText("Agent Name") as HTMLInputElement;
const lastSave = () => mocks.update.mock.calls.at(-1)?.[0].body;

beforeEach(() => {
    useWorkflowStore.getState().clearStore();
    mocks.update.mockReset().mockResolvedValue({ data: {} });
    mocks.getEffective.mockReset().mockResolvedValue({ data: mocks.layers });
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
        expect(nameField().value).toBe("Clinic bot");
        await click(screen.getByLabelText("Use Ambient Noise"));
        await click(screen.getByText("Save General Settings"));
        expect([undefined, "Clinic bot"]).toContain(lastSave().name);
    });
});

describe("the agent name in General", () => {
    it("follows a rename made in the header, and a later General save keeps it", async () => {
        await open("settings", "Agent Name", true);
        await click(screen.getByText("Rename in the header"));
        expect(nameField().value).toBe("Dental bot");
        expect(screen.queryByText("Unsaved changes")).toBeNull();
        await click(screen.getByLabelText("Use Ambient Noise"));
        await click(screen.getByText("Save General Settings"));
        expect(lastSave().workflow_configurations).toEqual({ ambient_noise_configuration: { enabled: true } });
        expect([undefined, "Dental bot"]).toContain(lastSave().name);
        expect(useWorkflowStore.getState().workflowName).toBe("Dental bot");
    });

    it("is saved when edited there, and follows the header again afterwards", async () => {
        await open("settings", "Agent Name", true);
        fireEvent.change(nameField(), { target: { value: "Vet bot" } });
        await click(screen.getByText("Save General Settings"));
        expect(lastSave()).toEqual({ name: "Vet bot", workflow_definition: null });
        expect(useWorkflowStore.getState().workflowName).toBe("Vet bot");
        expect(screen.queryByText("Unsaved changes")).toBeNull();
        await click(screen.getByText("Rename in the header"));
        expect(nameField().value).toBe("Dental bot");
    });
});

it("refuses an empty agent name with the words the header uses", async () => {
    await open("settings", "Agent Name", true);
    const saveButton = screen.getByText("Save General Settings") as HTMLButtonElement;
    for (const name of ["", "   "]) {
        fireEvent.change(nameField(), { target: { value: name } });
        expect(saveButton.disabled).toBe(true);
        expect(screen.getByRole("alert").textContent).toBe("Name cannot be empty");
    }
    fireEvent.change(nameField(), { target: { value: "Vet bot" } });
    expect(screen.queryByRole("alert")).toBeNull();
    await click(saveButton);
    expect(lastSave().name).toBe("Vet bot");
});

it("cannot save General with a turn stop timeout the API refuses", async () => {
    await open("settings", "Agent Name", true);
    const saveButton = screen.getByText("Save General Settings") as HTMLButtonElement;
    for (const [seconds, disabled] of [["0", true], ["2", false]] as const) {
        fireEvent.change(screen.getByLabelText("User Turn Stop Timeout (seconds)"), { target: { value: seconds } });
        expect(saveButton.disabled).toBe(disabled);
    }
});

it.each([
    ["the editor marks as invalid", "1 not a code", true],
    ["that are valid", "qualified", false],
])("with stored call dispositions %s, General can be saved only if they are valid", async (_case, code, disabled) => {
    const effective = { ...mocks.layers.effective, call_dispositions: [{ code, description: "Wants to proceed" }] };
    mocks.getEffective.mockResolvedValue({ data: { ...mocks.layers, effective } });
    await open("settings", "Agent Name", true);
    await click(screen.getByLabelText("Use Ambient Noise"));
    expect((screen.getByText("Save General Settings") as HTMLButtonElement).disabled).toBe(disabled);
});

it("cannot save General while an audio is uploading, and saves it once it is there", async () => {
    await open("settings", "Agent Name", true);
    await click(screen.getByLabelText("Use Ambient Noise"));
    const saveButton = screen.getByText("Save General Settings") as HTMLButtonElement;
    expect(saveButton.disabled).toBe(false);
    let answer: (value: unknown) => void = () => {};
    mocks.uploadUrl.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
    const file = new File(["audio"], "office.wav", { type: "audio/wav" });
    await act(async () => { fireEvent.change(document.querySelector("input[type=file]")!, { target: { files: [file] } }); });
    expect(saveButton.disabled).toBe(true);
    const uploaded = createUuid();
    await act(async () => { answer({ data: { upload_url: "https://storage.test/office", upload_fields: {}, storage_key: uploaded, storage_backend: "s3" } }); });
    expect(saveButton.disabled).toBe(false);
    await click(saveButton);
    expect(lastSave().workflow_configurations.ambient_noise_configuration).toMatchObject({ enabled: true, storage_key: uploaded });
});

it("keeps what was typed in another section when the re-read after a General save fails", async () => {
    await open("settings", "Agent Name", true);
    const words = () => screen.getByPlaceholderText(/^Enter words/) as HTMLTextAreaElement;
    fireEvent.change(words(), { target: { value: "net metering" } });
    await click(screen.getByLabelText("Use Ambient Noise"));
    mocks.getEffective.mockResolvedValueOnce({ error: { detail: "boom" } });
    await click(screen.getByText("Save General Settings"));
    expect(words().value).toBe("net metering");
    await click(screen.getByText("Save Dictionary"));
    expect(lastSave().workflow_configurations).toEqual({ ambient_noise_configuration: { enabled: true }, dictionary: "net metering" });
});

it("takes no edits in General while it saves, since the save re-seeds the form", async () => {
    await open("settings", "Agent Name", true);
    await click(screen.getByLabelText("Use Ambient Noise"));
    expect(nameField().closest("[inert]")).toBeNull();
    mocks.update.mockReturnValueOnce(new Promise(() => {}));
    await click(screen.getByText("Save General Settings"));
    expect(nameField().closest("[inert]")).not.toBeNull();
});
