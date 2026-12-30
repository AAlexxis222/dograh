import { act, fireEvent, render, renderHook, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { getAtPath, type SparseDocument } from "@/lib/workflowConfigurationLeaves";
import type { WorkflowConfigurations, WorkflowConfigurationState } from "@/types/workflow-configurations";

import { GENERAL_LEAVES, type GeneralForm, generalPatch, isUserTurnStopTimeoutValid, UnsavedChangesHint, useAgentName, UserTurnStopTimeoutField } from "./generalEdits";

const base = {
    ambient_noise_configuration: { enabled: false, volume: 0.3 },
    max_call_duration: 600,
    user_turn_stop_timeout: 4,
    call_dispositions: [{ code: "sold", description: "Sold" }],
    external_pbx_field_mappings: [],
    external_pbx_lead_headers: [],
} as unknown as WorkflowConfigurations;

const configuration = (own: SparseDocument = {}): WorkflowConfigurationState =>
    ({ effective: { ...base, ...own }, own, base, warnings: [] });

/** The form as it opens on a configuration: the effective value of every leaf. */
const formOf = ({ effective }: WorkflowConfigurationState): GeneralForm =>
    Object.fromEntries(Object.entries(GENERAL_LEAVES).map(([key, path]) => [key, getAtPath(effective, path)])) as GeneralForm;

describe("general settings save", () => {
    it("sends nothing for a form as it opened, so organization defaults are not frozen into the workflow", () => {
        const state = configuration({ max_call_duration: 900 });
        expect(generalPatch(state, true, formOf(state))).toEqual({ set: [], unset: [] });
    });

    it("sends only the leaves the user edited", () => {
        const state = configuration();
        expect(generalPatch(state, false, { ...formOf(state), ambientEnabled: true, maxCallDuration: 900 })).toEqual({
            set: [
                { path: ["ambient_noise_configuration", "enabled"], value: true },
                { path: ["max_call_duration"], value: 900 },
            ],
            unset: [],
        });
    });

    it("does not store the organization's audio with an edit of its volume or its switch", () => {
        const audio = { ...base.ambient_noise_configuration, storage_key: "org.wav", storage_backend: "s3", original_filename: "office.wav" };
        const state = { ...configuration(), effective: { ...base, ambient_noise_configuration: audio } };
        expect(generalPatch(state, false, { ...formOf(state), ambientVolume: 0.5 }).set)
            .toEqual([{ path: ["ambient_noise_configuration", "volume"], value: 0.5 }]);
        expect(generalPatch(state, false, { ...formOf(state), ambientEnabled: true }).set)
            .toEqual([{ path: ["ambient_noise_configuration", "enabled"], value: true }]);
    });

    it("unsets an emptied leaf the workflow stores", () => {
        const state = configuration({ user_turn_stop_timeout: 7 });
        expect(generalPatch(state, false, { ...formOf(state), userTurnStopTimeout: undefined }))
            .toEqual({ set: [], unset: [["user_turn_stop_timeout"]] });
    });

    it("sends the external PBX leaves only while the integration is on", () => {
        const state = configuration();
        const form = { ...formOf(state), externalPbxLeadHeaders: ["first_name"] };
        expect(generalPatch(state, false, form).set).toEqual([]);
        expect(generalPatch(state, true, form).set).toEqual([{ path: ["external_pbx_lead_headers"], value: ["first_name"] }]);
    });
});

it("counts a name typed back to the current one as not edited", () => {
    const { result, rerender } = renderHook((name: string) => useAgentName(name), { initialProps: "Old" });
    act(() => result.current.setName("Olda"));
    expect(result.current.editedName).toBe("Olda");
    act(() => result.current.setName("Old"));
    rerender("New");
    expect([result.current.name, result.current.editedName]).toEqual(["New", undefined]);
});

describe("user turn stop timeout", () => {
    it("accepts an empty field and any value above zero", () => {
        expect([undefined, 0.1, 0, -1].map(isUserTurnStopTimeoutValid)).toEqual([true, true, false, false]);
    });

    it("shows the inherited value again when an inherited one is emptied, and clears a stored one", () => {
        for (const [own, expected] of [[{}, 4], [{ user_turn_stop_timeout: 7 }, undefined]] as const) {
            const onChange = vi.fn();
            const { unmount } = render(<UserTurnStopTimeoutField value={7} onChange={onChange} configuration={configuration(own)} />);
            fireEvent.change(screen.getByLabelText(/User Turn Stop Timeout/), { target: { value: "" } });
            expect(onChange).toHaveBeenCalledExactlyOnceWith(expected);
            unmount();
        }
    });
});

it("hints at unsaved changes only while there are some", () => {
    const { rerender } = render(<UnsavedChangesHint isDirty={false} />);
    expect(screen.queryByText("Unsaved changes")).toBeNull();
    rerender(<UnsavedChangesHint isDirty />);
    expect(screen.getByText("Unsaved changes")).toBeTruthy();
});
