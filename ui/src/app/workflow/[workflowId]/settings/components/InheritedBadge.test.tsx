import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { EMPTY_PATCH } from "@/lib/workflowConfigurationLeaves";

import { InheritedBadge } from "./InheritedBadge";

const configuration = { own: { max_call_duration: 900 }, base: { max_call_duration: 300, dictionary: "" } };
const DURATION = ["max_call_duration"];

describe("InheritedBadge", () => {
    it("shows Inherited when own has no value at the path", () => {
        render(<InheritedBadge path={["dictionary"]} configuration={configuration} patch={EMPTY_PATCH} onRevert={vi.fn()} />);
        expect(screen.getByText("Inherited")).toBeTruthy();
        expect(screen.queryByRole("button")).toBeNull();
    });

    it("shows Custom with a revert action carrying the base value when own has the leaf", () => {
        const onRevert = vi.fn();
        render(<InheritedBadge path={DURATION} configuration={configuration} patch={EMPTY_PATCH} onRevert={onRevert} />);
        expect(screen.getByText("Custom")).toBeTruthy();
        fireEvent.click(screen.getByRole("button", { name: /use organization default \(300\)/i }));
        expect(onRevert).toHaveBeenCalledWith(["max_call_duration"]);
    });

    it.each([
        ["Inherited · unsaved", { set: [], unset: [DURATION] }],
        ["Custom · unsaved", { set: [{ path: DURATION, value: 60 }], unset: [] }],
        // An edit of another setting says nothing about this one.
        ["Custom", { set: [{ path: ["max_call_duration_extra"], value: 60 }], unset: [["dictionary"]] }],
    ])("reads %s from what the save would send", (mark, patch) => {
        render(<InheritedBadge path={DURATION} configuration={configuration} patch={patch} onRevert={vi.fn()} />);
        expect(screen.getByText(mark)).toBeTruthy();
    });

    it("names an empty organization value in words", () => {
        render(<InheritedBadge path={["dictionary"]} configuration={{ ...configuration, own: { dictionary: "mine" } }} patch={EMPTY_PATCH} onRevert={vi.fn()} />);
        expect(screen.getByRole("button").textContent).toBe("Use organization default (empty)");
        expect(screen.getByText("Custom").title).toBe("Set on this workflow; the organization default is empty.");
    });

    it("renders nothing for leaves that cannot be inherited", () => {
        const { container } = render(<InheritedBadge path={["external_pbx_lead_headers"]} configuration={configuration} patch={EMPTY_PATCH} />);
        expect(container.innerHTML).toBe("");
    });
});
