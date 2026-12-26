import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";

import { UnsavedChangesProvider } from "@/context/UnsavedChangesContext";
import type { WorkflowConfigurations } from "@/types/workflow-configurations";

import { ConfiguredDictionarySection } from "./WorkflowSettingsSections";

const section = (dictionary: string) => <UnsavedChangesProvider><ConfiguredDictionarySection
    configuration={{
        effective: { dictionary } as WorkflowConfigurations,
        own: { dictionary },
        base: { dictionary: "house words" } as WorkflowConfigurations,
        warnings: [],
    }}
    onSave={vi.fn()}
/></UnsavedChangesProvider>;
const words = () => (screen.getByRole("textbox") as HTMLTextAreaElement).value;

it("shows the dictionary in force and follows it when the stored one changes", () => {
    const { rerender } = render(section("net metering"));
    expect(words()).toBe("net metering");
    rerender(section("tretinoin"));
    expect(words()).toBe("tretinoin");
});
