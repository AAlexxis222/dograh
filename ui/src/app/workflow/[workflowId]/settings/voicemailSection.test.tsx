import { act, fireEvent, render, screen } from "@testing-library/react";
import { type ComponentProps, useState } from "react";
import { beforeEach, expect, it, vi } from "vitest";

import type { LLMConfigSelector } from "@/components/LLMConfigSelector";
import { UnsavedChangesProvider } from "@/context/UnsavedChangesContext";
import { createUuid } from "@/lib/uuid";
import { applyConfigurationPatch, type ConfigurationPatch, type SparseDocument } from "@/lib/workflowConfigurationLeaves";
import { resolveWorkflowConfigurations } from "@/types/workflow-configurations";

import { WorkflowSettingsSections } from "./WorkflowSettingsSections";

type SelectorProps = ComponentProps<typeof LLMConfigSelector>;

vi.mock("@/lib/auth", () => ({ useAuth: () => ({ user: null, loading: false }) }));
vi.mock("../components/EmbedDialog", () => ({ EmbedDialog: () => null }));
vi.mock("@/components/LLMConfigSelector", () => ({
    LLMConfigSelector: ({ provider, storedProvider, onProviderChange, model, onModelChange, apiKey, onApiKeyChange }: SelectorProps) => <>
        <input aria-label="Provider" value={provider} onChange={(e) => onProviderChange(e.target.value)} />
        <input aria-label="Model" value={model} onChange={(e) => onModelChange(e.target.value)} />
        <input aria-label="API Key" value={apiKey} onChange={(e) => onApiKeyChange(e.target.value)} />
        <output aria-label="Stored provider">{storedProvider}</output>
    </>,
}));
vi.stubGlobal("IntersectionObserver", class { observe() {} disconnect() {} });

const save = vi.fn<(patch: ConfigurationPatch) => Promise<void>>();
const OTHER_SECTIONS = ["general", "models", "variables", "dictionary", "prompt-caching", "deployment", "report", "identity"];

/** The voicemail section of a workflow whose saves land and are read back. */
function Workflow({ inherited, initialOwn }: { inherited: object; initialOwn: SparseDocument }) {
    const [own, setOwn] = useState(initialOwn);
    const base = { voicemail_detection: inherited };
    const effective = { voicemail_detection: { ...inherited, ...(own.voicemail_detection as object) } };
    return <UnsavedChangesProvider><WorkflowSettingsSections
        workflowId={7} workflowName="Clinic bot" hide={OTHER_SECTIONS}
        configurationState={resolveWorkflowConfigurations({ effective, own, base })}
        defaultCallDispositions={[]} defaultAnswerClassifierPrompt="Built-in text" textChatInactivityTimeoutConstraints={null} widgetTextDefaults={null}
        templateContextVariables={{}} saveTemplateContextVariables={vi.fn()} saveDictionary={vi.fn()}
        saveWorkflowConfigurations={async (patch) => { await save(patch); setOwn(applyConfigurationPatch(own, patch)); }}
    /></UnsavedChangesProvider>;
}

/** Opens it on what the organization sets and, when given, the workflow's own block. */
function open(inherited: object, ownBlock?: object) {
    render(<Workflow inherited={inherited} initialOwn={ownBlock ? { voicemail_detection: ownBlock } : {}} />);
}

const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
const pressSave = () => act(async () => { fireEvent.click(screen.getByText("Save Voicemail Settings")); });
/** The leaves the save stored, by name. */
const stored = () => Object.fromEntries(save.mock.lastCall![0].set.map(({ path, value }) => [path[1], value]));

beforeEach(() => { save.mockReset().mockResolvedValue(undefined); });

it("saves the switches, the provider, the model and the key on screen", async () => {
    open({ enabled: false, use_workflow_llm: true, provider: "groq", model: "llama" });
    fireEvent.click(screen.getByLabelText("Enable voicemail and screening handling"));
    fireEvent.click(screen.getByLabelText("Use Workflow LLM"));
    const typed = createUuid();
    type("Provider", "azure");
    type("Model", "house-model");
    type("API Key", typed);
    await pressSave();
    expect(stored()).toEqual({ enabled: true, use_workflow_llm: false, provider: "azure", model: "house-model", api_key: typed });
});

it("tells the selector which provider is stored, also after another one is chosen", () => {
    open({ enabled: true, use_workflow_llm: false, provider: "aws_bedrock" });
    type("Provider", "groq");
    expect(screen.getByLabelText("Stored provider").textContent).toBe("aws_bedrock");
});

it("overrides the organization's classifier instructions when the box is cleared", async () => {
    open({ enabled: true, system_prompt: "House text" });
    type("Classifier instructions", "");
    await pressSave();
    expect(stored()).toEqual({ system_prompt: "" });
});

const value = (label: string) => (screen.getByLabelText(label) as HTMLInputElement).value;
const wayBack = () => screen.queryByRole("button", { name: /use organization default/i });
const ORG_KEY = createUuid();
const OWN_KEY = createUuid();
const ORGANIZATION = { enabled: true, use_workflow_llm: false, provider: "groq", model: "llama", api_key: ORG_KEY };
const OWN = { use_workflow_llm: false, provider: "azure", model: "house-model", api_key: OWN_KEY, system_prompt: "Own text" };
const onScreen = () => [value("Provider"), value("Model"), value("API Key"), value("Classifier instructions")];

it("says when the settings are the organization's, with nothing to go back from", () => {
    open(ORGANIZATION);
    screen.getByText("Inherited");
    expect(wayBack()).toBeNull();
});

it("goes back to the organization's block: unsets it whole and shows its values once saved", async () => {
    open(ORGANIZATION, OWN);
    fireEvent.click(screen.getByRole("button", { name: "Use organization default (enabled)" }));
    screen.getByText("Inherited · unsaved");
    const organizations = ["groq", "llama", ORG_KEY, "Built-in text"];
    expect(onScreen()).toEqual(organizations);
    expect(screen.getByLabelText("Stored provider").textContent).toBe("groq");
    await pressSave();
    expect(save.mock.lastCall![0]).toEqual({ set: [], unset: [["voicemail_detection"]] });
    expect(onScreen()).toEqual(organizations);
    screen.getByText("Inherited");
    expect(wayBack()).toBeNull();
});

it("drops the way back on an edit, without sending the organization's key as the workflow's", async () => {
    open(ORGANIZATION, OWN);
    fireEvent.click(wayBack()!);
    type("Classifier instructions", "Contestador");
    expect(screen.queryByText("Inherited · unsaved")).toBeNull();
    expect(value("API Key")).toBe(OWN_KEY);
    await pressSave();
    expect(save.mock.lastCall![0].unset).toEqual([]);
    expect(stored()).toEqual({ provider: "groq", model: "llama", system_prompt: "Contestador" });
});

it("saves a key typed after going back", async () => {
    open(ORGANIZATION, OWN);
    fireEvent.click(wayBack()!);
    const typed = createUuid();
    type("API Key", typed);
    await pressSave();
    expect(stored()).toMatchObject({ provider: "groq", model: "llama", api_key: typed });
});

it("shows the organization's recorded message after going back from a written one", () => {
    const message = { enabled: true, voicemail_action: "leave_message" };
    open({ ...message, voicemail_message: { recording_pk: 3 } }, { voicemail_message: { text: "Call us" } });
    const format = () => (screen.getAllByLabelText("Message format")[0] as HTMLSelectElement).value;
    expect(format()).toBe("text");
    fireEvent.click(wayBack()!);
    expect(format()).toBe("audio");
});

it("takes no edits while it saves, since the save re-seeds it", async () => {
    let land: () => void = () => {};
    save.mockReturnValueOnce(new Promise<void>((resolve) => { land = resolve; }));
    open({ enabled: true });
    const locked = () => screen.getByLabelText("Classifier instructions").closest("[inert]") !== null;
    type("Classifier instructions", "Contestador");
    expect(locked()).toBe(false);
    await pressSave();
    expect(locked()).toBe(true);
    await act(async () => { land(); });
    expect(locked()).toBe(false);
});
