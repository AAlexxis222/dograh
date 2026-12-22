import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { CredentialResponse } from "@/client/types.gen";

import { CredentialSelector } from "./credential-selector";

const mocks = vi.hoisted(() => ({
    listCredentials: vi.fn(),
    createCredential: vi.fn(),
}));

vi.mock("@/client", () => ({
    listCredentialsApiV1CredentialsGet: mocks.listCredentials,
    createCredentialApiV1CredentialsPost: mocks.createCredential,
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

async function renderSelected(value: string) {
    const onChange = vi.fn();
    render(<CredentialSelector value={value} onChange={onChange} />);
    await waitFor(() => expect(screen.getByRole("combobox").textContent).not.toBe("Loading..."));
    return { onChange };
}

beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    mocks.createCredential.mockReset();
    mocks.listCredentials.mockReset();
    mocks.listCredentials.mockResolvedValue({ data: [current] });
});

describe("CredentialSelector", () => {
    it("selects a credential it has just created", async () => {
        const created = credential("created", { allowed_origin: "https://api.example.com" });
        mocks.createCredential.mockResolvedValue({ data: created });
        const { onChange } = await renderSelected("");

        fireEvent.click(screen.getByRole("button", { name: "Add new credential" }));
        fireEvent.change(screen.getByLabelText("Name *"), { target: { value: "created" } });
        fireEvent.change(screen.getByLabelText("Allowed URL *"), { target: { value: "https://api.example.com" } });
        fireEvent.click(screen.getByRole("button", { name: "Create" }));

        await waitFor(() => expect(onChange).toHaveBeenCalledExactlyOnceWith("created"));
    });
});
