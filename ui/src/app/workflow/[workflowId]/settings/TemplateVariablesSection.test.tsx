import { act, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { toast } from "sonner";
import { expect, it, vi } from "vitest";

import { UnsavedChangesProvider } from "@/context/UnsavedChangesContext";

import { TemplateVariablesSection } from "./WorkflowSettingsSections";

vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }));

/** The section on a store that keeps what is saved, like the editor's. */
function Host({ onSave }: { onSave: (variables: Record<string, string>) => Promise<void> }) {
    const [variables, setVariables] = useState<Record<string, string>>({});
    return <UnsavedChangesProvider>
        <TemplateVariablesSection templateContextVariables={variables} onSave={async (next) => { await onSave(next); setVariables(next); }} />
    </UnsavedChangesProvider>;
}

async function typeAndSave(key: string, value: string) {
    fireEvent.change(screen.getByLabelText("Key"), { target: { value: key } });
    fireEvent.change(screen.getByLabelText("Value"), { target: { value } });
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Save Variables" })); });
}

it("keeps a variable saved without pressing Add when the next one is saved", async () => {
    const onSave = vi.fn(async () => undefined);
    render(<Host onSave={onSave} />);
    await typeAndSave("a", "1");
    expect(screen.getByText("a")).toBeTruthy();
    expect((screen.getByLabelText("Key") as HTMLInputElement).value).toBe("");
    await typeAndSave("b", "2");
    expect(onSave.mock.calls).toEqual([[{ a: "1" }], [{ a: "1", b: "2" }]]);
    expect(screen.queryByText("Unsaved changes")).toBeNull();
});

it("says why a save was refused and keeps what was typed", async () => {
    render(<Host onSave={vi.fn().mockRejectedValue(new Error("The draft is locked"))} />);
    await typeAndSave("a", "1");
    expect(toast.error).toHaveBeenCalledExactlyOnceWith("The draft is locked");
    expect(screen.getByText("a")).toBeTruthy();
    expect(screen.getByText("Unsaved changes")).toBeTruthy();
});
