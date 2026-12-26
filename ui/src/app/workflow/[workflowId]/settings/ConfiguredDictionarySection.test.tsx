import { act, fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";

import { UnsavedChangesProvider } from "@/context/UnsavedChangesContext";
import type { WorkflowConfigurations } from "@/types/workflow-configurations";

import { ConfiguredDictionarySection } from "./WorkflowSettingsSections";

const section = (dictionary: string, onSave = async () => {}) => <UnsavedChangesProvider><ConfiguredDictionarySection
    configuration={{
        effective: { dictionary } as WorkflowConfigurations,
        own: { dictionary },
        base: { dictionary: "house words" } as WorkflowConfigurations,
        warnings: [],
    }}
    onSave={onSave}
/></UnsavedChangesProvider>;
const words = () => (screen.getByRole("textbox") as HTMLTextAreaElement).value;

it("shows the dictionary in force and follows it when the stored one changes", () => {
    const { rerender } = render(section("net metering"));
    expect(words()).toBe("net metering");
    rerender(section("tretinoin"));
    expect(words()).toBe("tretinoin");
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
