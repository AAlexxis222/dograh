import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { CredentialResponse } from "@/client/types.gen";

import { CredentialSelector } from "./credential-selector";

const mocks = vi.hoisted(() => ({
    listCredentials: vi.fn(),
    createCredential: vi.fn(),
    updateCredential: vi.fn(),
}));

vi.mock("@/client", () => ({
    listCredentialsApiV1CredentialsGet: mocks.listCredentials,
    createCredentialApiV1CredentialsPost: mocks.createCredential,
    updateCredentialApiV1CredentialsCredentialUuidPut: mocks.updateCredential,
}));

vi.mock("@/lib/auth", () => ({
    useAuth: () => ({ getAccessToken: async () => "access-token" }),
}));

function credential(uuid: string, overrides: Partial<CredentialResponse> = {}): CredentialResponse {
    return {
        uuid,
        name: uuid,
        description: null,
        credential_type: "bearer_token",
        allowed_origin: null,
        created_at: "2026-12-22T00:00:00Z",
        updated_at: null,
        ...overrides,
    };
}

const current = credential("current", { allowed_origin: "https://api.example.com" });
const old = credential("old");
const older = credential("older");
const open = credential("open", { credential_type: "none" });

const WARNING = /saved without an allowed URL/;

async function renderSelected(value: string) {
    const onChange = vi.fn();
    const view = render(<CredentialSelector value={value} onChange={onChange} />);
    await waitFor(() => expect(screen.getByRole("combobox").textContent).not.toBe("Loading..."));
    return { onChange, ...view };
}

beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    mocks.createCredential.mockReset();
    mocks.updateCredential.mockReset();
    mocks.listCredentials.mockReset();
    mocks.listCredentials.mockResolvedValue({ data: [current, old, older, open] });
});

describe("CredentialSelector", () => {
    it("shows where each credential may be sent and marks those that have to be saved again", async () => {
        await renderSelected("");

        fireEvent.keyDown(screen.getByRole("combobox"), { key: "Enter" });

        const options = await screen.findAllByRole("option");
        expect(options.map((option) => option.textContent)).toEqual([
            "No authentication",
            "current (bearer_token) · https://api.example.com",
            "old (bearer_token) · needs to be saved again",
            "older (bearer_token) · needs to be saved again",
            "open (none)",
        ]);
    });

    it.each(["", "current", "open"])("does not warn when '%s' is selected", async (value) => {
        await renderSelected(value);

        expect(screen.queryByText(WARNING)).toBeNull();
        expect(screen.queryByRole("button", { name: "Save again" })).toBeNull();
    });

    it("saves the selected credential again without changing the selection", async () => {
        const savedAgain = { ...old, allowed_origin: "https://crm.example.com" };
        mocks.updateCredential.mockResolvedValue({ data: savedAgain });
        const { onChange } = await renderSelected("old");
        screen.getByText(WARNING);

        fireEvent.click(screen.getByRole("button", { name: "Save again" }));
        fireEvent.change(screen.getByLabelText("Token"), { target: { value: "secret" } });
        fireEvent.change(screen.getByLabelText("Allowed URL *"), { target: { value: "https://crm.example.com" } });
        mocks.listCredentials.mockResolvedValue({ data: [current, savedAgain, older, open] });
        fireEvent.click(screen.getByRole("button", { name: "Save" }));

        await waitFor(() => expect(screen.queryByText(WARNING)).toBeNull());
        expect(screen.queryByRole("dialog")).toBeNull();
        expect(mocks.updateCredential.mock.calls[0][0].path).toEqual({ credential_uuid: "old" });
        expect(mocks.createCredential).not.toHaveBeenCalled();
        expect(onChange).not.toHaveBeenCalled();
    });

    it("opens the dialog with the credential that is selected now", async () => {
        const { rerender } = await renderSelected("old");

        rerender(<CredentialSelector value="older" onChange={vi.fn()} />);
        fireEvent.click(screen.getByRole("button", { name: "Save again" }));

        expect((screen.getByLabelText("Name *") as HTMLInputElement).value).toBe("older");
    });

    it("offers nothing to save when it is disabled", async () => {
        render(<CredentialSelector value="old" onChange={vi.fn()} disabled />);

        await screen.findByText(WARNING);
        expect((screen.getByRole("button", { name: "Save again" }) as HTMLButtonElement).disabled).toBe(true);
    });

    it("selects a credential it has just created", async () => {
        const created = credential("created", { allowed_origin: "https://api.example.com" });
        mocks.createCredential.mockResolvedValue({ data: created });
        const { onChange } = await renderSelected("");

        fireEvent.click(screen.getByRole("button", { name: "Add new credential" }));
        fireEvent.change(screen.getByLabelText("Name *"), { target: { value: "created" } });
        fireEvent.change(screen.getByLabelText("Token"), { target: { value: "secret" } });
        fireEvent.change(screen.getByLabelText("Allowed URL *"), { target: { value: "https://api.example.com" } });
        fireEvent.click(screen.getByRole("button", { name: "Create" }));

        await waitFor(() => expect(onChange).toHaveBeenCalledExactlyOnceWith("created"));
        expect(mocks.updateCredential).not.toHaveBeenCalled();
    });
});
