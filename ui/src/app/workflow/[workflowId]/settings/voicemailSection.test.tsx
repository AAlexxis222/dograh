import { act, fireEvent, render, screen, within } from "@testing-library/react";
import type { ComponentProps } from "react";
import { beforeEach, expect, it, vi } from "vitest";

import type { LLMConfigSelector } from "@/components/LLMConfigSelector";
import { SavedNotReloadedError } from "@/lib/apiError";
import { createUuid } from "@/lib/uuid";
import type { ConfigurationPatch } from "@/lib/workflowConfigurationLeaves";

import { SectionHarness } from "./sectionHarness";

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

const section = (inherited: object, ownBlock?: object) => <SectionHarness
    section="voicemail" base={{ voicemail_detection: inherited }} initialOwn={ownBlock ? { voicemail_detection: ownBlock } : {}}
    save={save} classifierPrompt="Built-in text"
/>;

/** Opens it on what the organization sets and, when given, the workflow's own block. */
const open = (inherited: object, ownBlock?: object) => render(section(inherited, ownBlock));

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

it.each([
    ["an inherited block", undefined, "Custom · unsaved"],
    ["a block of its own", OWN, "Custom · unsaved"],
    // Emptying the only leaf the workflow stores leaves it without a block.
    ["the last leaf of its own", { system_prompt: "Own text" }, "Inherited · unsaved"],
])("says what the save will do once %s is edited", (_, own, mark) => {
    open(ORGANIZATION, own);
    expect(screen.queryByText(/· unsaved/)).toBeNull();
    type("Classifier instructions", mark.startsWith("Custom") ? "Contestador" : "");
    expect(screen.queryByText(/· unsaved/)?.textContent).toBe(mark);
});

const instructions = () => screen.getByLabelText("Classifier instructions");
/** No control in it takes an edit, but its disclosures open. */
const disabled = () => instructions().matches(":disabled");
/** Nothing in it answers. */
const inert = () => instructions().closest("[inert]") !== null;
const keep = () => screen.queryByRole("button", { name: "Keep this workflow's settings" });
const saveButton = () => screen.getByText("Save Voicemail Settings") as HTMLButtonElement;

it("shows the organization's block disabled while the way back is pending", () => {
    open(ORGANIZATION, OWN);
    expect(disabled()).toBe(false);
    expect(keep()).toBeNull();
    fireEvent.click(wayBack()!);
    expect(disabled()).toBe(true);
    expect(keep()).not.toBeNull();
});

it("leaves the disclosures of the pending way back in reach, with every control in them disabled", async () => {
    open({ ...ORGANIZATION, voicemail_action: "leave_message", voicemail_message: { recording_pk: 3 } }, OWN);
    fireEvent.click(wayBack()!);
    // jsdom does not open a disclosure on a click; a browser does unless it is inert.
    for (const name of ["Timing", "Classification model"]) expect(screen.getByText(name).closest("[inert]")).toBeNull();
    const controls = [...screen.getByText("Timing").closest("fieldset")!.querySelectorAll<HTMLElement>("button, input, select, textarea")];
    expect(controls.length).toBeGreaterThanOrEqual(12);
    expect(controls.filter((control) => !control.matches(":disabled"))).toEqual([]);
    const states = () => controls.map((control) => [control.getAttribute("aria-checked"), (control as HTMLInputElement).value]);
    const before = states();
    // Unlike a dispatched event, a click() is ignored by a disabled control, as the user's is.
    act(() => controls.forEach((control) => control.click()));
    expect(states()).toEqual(before);
    await pressSave();
    expect(save.mock.lastCall![0]).toEqual({ set: [], unset: [["voicemail_detection"]] });
});

it("keeps the workflow's settings: the whole block is back as stored, with nothing to save", async () => {
    open(ORGANIZATION, OWN);
    type("Model", "never saved");
    type("Classifier instructions", "Never saved");
    fireEvent.click(wayBack()!);
    expect(keep()).not.toBeNull();
    fireEvent.click(keep()!);
    expect(onScreen()).toEqual(["azure", "house-model", OWN_KEY, "Own text"]);
    expect(screen.getByLabelText("Stored provider").textContent).toBe("azure");
    screen.getByText("Custom");
    expect([disabled(), saveButton().disabled]).toEqual([false, true]);
    type("Classifier instructions", "Contestador");
    await pressSave();
    expect(save.mock.lastCall![0].unset).toEqual([]);
    expect(stored()).toEqual({ system_prompt: "Contestador" });
});

it("takes edits again once the way back is saved, and stores only what is edited", async () => {
    open({ enabled: true, system_prompt: "House text\n" }, { screening_wait_ms: 5000 });
    fireEvent.click(wayBack()!);
    expect(disabled()).toBe(true);
    await pressSave();
    expect(disabled()).toBe(false);
    type("Screening wait (seconds)", "9");
    await pressSave();
    expect(stored()).toEqual({ screening_wait_ms: 9000 });
});

it("goes back to an organization's block that asks for a message and has none", async () => {
    open({ enabled: true, voicemail_action: "leave_message" }, { voicemail_message: { text: "Call us" } });
    fireEvent.click(wayBack()!);
    expect(saveButton().disabled).toBe(false);
    await pressSave();
    expect(save.mock.lastCall![0]).toEqual({ set: [], unset: [["voicemail_detection"]] });
});

it("keeps naming the workflow's stored provider when the organization's is chosen by hand", () => {
    open(ORGANIZATION, OWN);
    type("Provider", "groq");
    expect(screen.getByLabelText("Stored provider").textContent).toBe("azure");
});

it("saves another provider with the key typed for it", async () => {
    open(ORGANIZATION, OWN);
    const typed = createUuid();
    type("Provider", "groq");
    type("API Key", typed);
    await pressSave();
    expect(stored()).toEqual({ provider: "groq", api_key: typed });
});

const LEAVE_MESSAGE = { enabled: true, voicemail_action: "leave_message" };
const WRITTEN = { text: "Call us", recording_id: null, recording_pk: null };

it.each([
    ["Voicemail message", "voicemail_message", { recording_pk: 3 }],
    ["Voicemail message", "voicemail_message", { recording_id: "rec-3" }],
    ["Screening message", "screening_message", { recording_pk: 3 }],
    ["Screening message", "screening_message", { recording_id: "rec-3" }],
])("replaces the organization's recorded %s (%s) with a written one", async (label, leaf, recording) => {
    open({ ...LEAVE_MESSAGE, voicemail_message: { text: "Bye" }, [leaf]: recording });
    expect(saveButton().disabled).toBe(true);
    const format = () => within(screen.getByRole("group", { name: label })).getByLabelText("Message format") as HTMLSelectElement;
    expect(format().value).toBe("audio");
    fireEvent.change(format(), { target: { value: "text" } });
    type(label, "Call us");
    await pressSave();
    expect(stored()).toEqual({ [leaf]: WRITTEN });
    expect([format().value, value(label)]).toEqual(["text", "Call us"]);
});

it.each([
    ["inherited", { text: "House" }, undefined],
    ["inherited, with an empty reference", { text: "House", recording_id: null }, undefined],
    ["of its own", {}, { text: "House" }],
])("has nothing to save once a message %s is typed over and typed back", async (_, inherited, own) => {
    open({ ...LEAVE_MESSAGE, voicemail_message: { text: "Bye" }, screening_message: inherited }, own && { screening_message: own });
    type("Screening message", "House!");
    expect(screen.queryByText("Custom · unsaved")).not.toBeNull();
    type("Screening message", "House");
    expect(screen.queryByText(/· unsaved/)).toBeNull();
    expect(saveButton().disabled).toBe(true);
    type("Screening wait (seconds)", "9");
    await pressSave();
    expect(stored()).toEqual({ screening_wait_ms: 9000 });
});

it("has nothing to save once a message is typed and deleted where there was none", async () => {
    open({ enabled: true });
    type("Screening message", "x");
    expect(screen.queryByText("Custom · unsaved")).not.toBeNull();
    type("Screening message", "");
    expect(screen.queryByText(/· unsaved/)).toBeNull();
    expect(saveButton().disabled).toBe(true);
    type("Screening wait (seconds)", "9");
    await pressSave();
    expect(stored()).toEqual({ screening_wait_ms: 9000 });
});

it.each([
    ["the organization's", { text: "House" }, undefined],
    ["the workflow's", {}, { text: "House" }],
])("stores the empty text once %s message is emptied", async (_, inherited, own) => {
    open({ enabled: true, screening_message: inherited }, own && { screening_message: own });
    type("Screening message", "");
    await pressSave();
    expect(stored()).toEqual({ screening_message: { text: "", recording_id: null, recording_pk: null } });
});

it("shows the organization's recorded message after going back from a written one", () => {
    open({ ...LEAVE_MESSAGE, voicemail_message: { recording_pk: 3 } }, { voicemail_message: WRITTEN });
    const format = () => (screen.getAllByLabelText("Message format")[0] as HTMLSelectElement).value;
    expect(format()).toBe("text");
    fireEvent.click(wayBack()!);
    expect(format()).toBe("audio");
});

it("offers neither way out while it saves, since the save re-seeds it", async () => {
    let land: () => void = () => {};
    save.mockImplementation(() => new Promise<void>((resolve) => { land = resolve; }));
    open(ORGANIZATION, OWN);
    type("Classifier instructions", "Contestador");
    await pressSave();
    expect((wayBack() as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(wayBack()!);
    expect(screen.queryByText("Inherited · unsaved")).toBeNull();
    await act(async () => { land(); });
    expect((wayBack() as HTMLButtonElement).disabled).toBe(false);

    fireEvent.click(wayBack()!);
    await pressSave();
    expect((keep() as HTMLButtonElement).disabled).toBe(true);
    await act(async () => { land(); });
    screen.getByText("Inherited");
});

it("takes no edits while it saves, since the save re-seeds it", async () => {
    let land: () => void = () => {};
    save.mockReturnValueOnce(new Promise<void>((resolve) => { land = resolve; }));
    open({ enabled: true });
    type("Classifier instructions", "Contestador");
    expect(inert()).toBe(false);
    await pressSave();
    expect(inert()).toBe(true);
    await act(async () => { land(); });
    expect(inert()).toBe(false);
});

it("opens a block that names a provider and no key with nothing to save", async () => {
    open({ enabled: true, use_workflow_llm: false }, { use_workflow_llm: false, provider: "azure", model: "house-model" });
    expect(value("API Key")).toBe("");
    expect(screen.queryByText(/· unsaved/)).toBeNull();
    screen.getByText("Custom");
    expect(saveButton().disabled).toBe(true);
    type("Classifier instructions", "Contestador");
    await pressSave();
    expect(stored()).toEqual({ system_prompt: "Contestador" });
});

it.each([
    ["the way back", () => fireEvent.click(wayBack()!)],
    ["an edit", () => type("Classifier instructions", "Contestador")],
])("does not offer to keep settings it no longer has once %s was saved and not read back", async (_, change) => {
    save.mockRejectedValueOnce(new SavedNotReloadedError());
    open(ORGANIZATION, OWN);
    change();
    await pressSave();
    if (wayBack()) fireEvent.click(wayBack()!);
    screen.getByText("Inherited · unsaved");
    expect(keep()).toBeNull();
    // Saving again reads what is stored, and the form follows it.
    await pressSave();
    screen.getByText("Inherited");
    expect(onScreen()).toEqual(["groq", "llama", ORG_KEY, "Built-in text"]);
});

it("does not offer to keep them either when another section's save was read back meanwhile", async () => {
    let fail: (error: Error) => void = () => {};
    save.mockReturnValueOnce(new Promise<void>((_, reject) => { fail = reject; }));
    const { rerender } = open(ORGANIZATION, OWN);
    fireEvent.click(wayBack()!);
    await pressSave();
    // The same voicemail values in a new configuration object.
    rerender(section(ORGANIZATION, OWN));
    expect(keep()).not.toBeNull();
    await act(async () => { fail(new SavedNotReloadedError()); });
    screen.getByText("Inherited · unsaved");
    expect(keep()).toBeNull();
});

it("offers it again for a later way back, once what was saved is read, also with a block equal to the organization's", async () => {
    save.mockRejectedValueOnce(new SavedNotReloadedError());
    open(ORGANIZATION, ORGANIZATION);
    fireEvent.click(wayBack()!);
    await pressSave();
    expect(keep()).toBeNull();
    await pressSave();
    screen.getByText("Inherited");
    type("Classifier instructions", "Contestador");
    await pressSave();
    fireEvent.click(wayBack()!);
    expect(keep()).not.toBeNull();
});

it("still offers to keep the workflow's settings after a save that did not land", async () => {
    save.mockRejectedValueOnce(new Error("offline"));
    open(ORGANIZATION, OWN);
    fireEvent.click(wayBack()!);
    await pressSave();
    fireEvent.click(keep()!);
    expect(onScreen()).toEqual(["azure", "house-model", OWN_KEY, "Own text"]);
});
