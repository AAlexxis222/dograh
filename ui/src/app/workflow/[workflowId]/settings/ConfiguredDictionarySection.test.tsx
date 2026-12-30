import { act, fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";

import { UnsavedChangesProvider } from "@/context/UnsavedChangesContext";
import type { ConfigurationPatch } from "@/lib/workflowConfigurationLeaves";
import type { WorkflowConfigurations } from "@/types/workflow-configurations";

import { ConfiguredDictionarySection } from "./WorkflowSettingsSections";

const section = (
    dictionary: string,
    onSave: (dictionary: string) => Promise<void> = async () => {},
    own: { dictionary?: string } = { dictionary },
    onRevert: (patch: ConfigurationPatch) => Promise<void> = async () => {},
) => <UnsavedChangesProvider><ConfiguredDictionarySection
    configuration={{
        effective: { dictionary } as WorkflowConfigurations,
        own,
        base: { dictionary: "house words" } as WorkflowConfigurations,
        warnings: [],
    }}
    onSave={onSave}
    onRevert={onRevert}
/></UnsavedChangesProvider>;
const words = () => (screen.getByRole("textbox") as HTMLTextAreaElement).value;

it("shows the dictionary in force and follows it when the stored one changes", () => {
    const { rerender } = render(section("net metering"));
    expect(words()).toBe("net metering");
    rerender(section("tretinoin"));
    expect(words()).toBe("tretinoin");
});

const wayBack = () => screen.queryByRole("button", { name: /use organization default/i });
const pressSave = () => act(async () => { fireEvent.click(screen.getByRole("button", { name: "Save Dictionary" })); });

it("says when the dictionary is the organization's, with nothing to go back from", () => {
    render(section("house words", undefined, {}));
    screen.getByText("Inherited");
    expect(wayBack()).toBeNull();
});

it("goes back to the organization's dictionary: unsets it and shows those words once saved", async () => {
    const [onSave, onRevert] = [vi.fn(async () => {}), vi.fn(async () => {})];
    const { rerender } = render(section("net metering", onSave, undefined, onRevert));
    fireEvent.click(wayBack()!);
    expect(words()).toBe("house words");
    screen.getByText("Inherited · unsaved");
    await pressSave();
    expect(onRevert).toHaveBeenCalledExactlyOnceWith({ set: [], unset: [["dictionary"]] });
    expect(onSave).not.toHaveBeenCalled();
    rerender(section("house words", onSave, {}));
    expect(words()).toBe("house words");
    screen.getByText("Inherited");
});

it.each([
    ["inherited", {}, false],
    ["its own", { dictionary: "net metering" }, true],
])("marks words typed over %s ones as the workflow's own, unsaved", (_, own, offersWayBack) => {
    render(section("net metering", undefined, own));
    expect(screen.queryByText(/· unsaved/)).toBeNull();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "tretinoin" } });
    expect(screen.queryByText("Custom · unsaved")).not.toBeNull();
    expect(wayBack() !== null).toBe(offersWayBack);
});

it("goes back on words of its own that equal the organization's", async () => {
    const onRevert = vi.fn(async () => {});
    render(section("house words", undefined, undefined, onRevert));
    screen.getByText("Custom");
    fireEvent.click(wayBack()!);
    expect((screen.getByRole("button", { name: "Save Dictionary" }) as HTMLButtonElement).disabled).toBe(false);
    await pressSave();
    expect(onRevert).toHaveBeenCalledExactlyOnceWith({ set: [], unset: [["dictionary"]] });
});

it("saves the words typed after going back", async () => {
    const onSave = vi.fn(async () => {});
    render(section("net metering", onSave));
    fireEvent.click(wayBack()!);
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "tretinoin" } });
    expect(screen.queryByText("Inherited · unsaved")).toBeNull();
    await pressSave();
    expect(onSave).toHaveBeenCalledExactlyOnceWith("tretinoin");
});

it("takes no edits while it saves, since the save re-seeds it", async () => {
    let land: () => void = () => {};
    render(section("net metering", () => new Promise<void>((resolve) => { land = resolve; })));
    const locked = () => screen.getByRole("textbox", { hidden: true }).closest("[inert]") !== null;
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "tretinoin" } });
    expect(locked()).toBe(false);
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Save Dictionary" })); });
    expect(locked()).toBe(true);
    await act(async () => { land(); });
    expect(locked()).toBe(false);
});

it("offers no way back while it saves, since the save re-seeds it", async () => {
    let land: () => void = () => {};
    render(section("net metering", () => new Promise<void>((resolve) => { land = resolve; })));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "tretinoin" } });
    await pressSave();
    expect((wayBack() as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(wayBack()!);
    expect(words()).toBe("tretinoin");
    await act(async () => { land(); });
    expect((wayBack() as HTMLButtonElement).disabled).toBe(false);
});
