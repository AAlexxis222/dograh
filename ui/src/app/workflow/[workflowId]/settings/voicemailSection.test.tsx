import { act, fireEvent, render, screen } from "@testing-library/react";
import type { ComponentProps } from "react";
import { beforeEach, expect, it, vi } from "vitest";

import type { LLMConfigSelector } from "@/components/LLMConfigSelector";
import { UnsavedChangesProvider } from "@/context/UnsavedChangesContext";
import { createUuid } from "@/lib/uuid";
import type { ConfigurationPatch } from "@/lib/workflowConfigurationLeaves";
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

/** The voicemail section of a workflow that inherits these settings from its organization. */
function open(inherited: object) {
    const base = { voicemail_detection: inherited };
    render(<UnsavedChangesProvider><WorkflowSettingsSections
        workflowId={7} workflowName="Clinic bot" hide={OTHER_SECTIONS}
        configurationState={resolveWorkflowConfigurations({ effective: base, own: {}, base })}
        defaultCallDispositions={[]} defaultAnswerClassifierPrompt="Built-in text" textChatInactivityTimeoutConstraints={null} widgetTextDefaults={null}
        templateContextVariables={{}} saveWorkflowConfigurations={save} saveTemplateContextVariables={vi.fn()} saveDictionary={vi.fn()}
    /></UnsavedChangesProvider>);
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
