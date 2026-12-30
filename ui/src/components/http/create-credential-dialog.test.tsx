import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { CreateCredentialDialog } from "./create-credential-dialog";

const mocks = vi.hoisted(() => ({
    createCredential: vi.fn(),
    updateCredential: vi.fn(),
}));

vi.mock("@/client", () => ({
    createCredentialApiV1CredentialsPost: mocks.createCredential,
    updateCredentialApiV1CredentialsCredentialUuidPut: mocks.updateCredential,
}));

// The dialog and the select each trap the focus, and in jsdom they take it from each other without end.
vi.mock("@/components/ui/dialog", () => ({
    Dialog: ({ open, children }: { open: boolean; children: ReactNode }) =>
        open ? <div role="dialog">{children}</div> : null,
    DialogContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    DialogDescription: ({ children }: { children: ReactNode }) => <p>{children}</p>,
    DialogFooter: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    DialogHeader: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    DialogTitle: ({ children }: { children: ReactNode }) => <h2>{children}</h2>,
}));

vi.mock("@/lib/auth", () => ({
    useAuth: () => ({ getAccessToken: async () => "access-token" }),
}));

const saved = {
    uuid: "cred-1",
    name: "CRM key",
    description: null,
    credential_type: "bearer_token",
    allowed_origin: "https://api.example.com",
    created_at: "2026-12-22T00:00:00Z",
    updated_at: null,
};

function type(label: string, value: string) {
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
}

function button(name: string): HTMLButtonElement {
    return screen.getByRole("button", { name });
}

async function chooseType(name: string) {
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Enter" });
    fireEvent.click(await screen.findByRole("option", { name }));
}

beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    mocks.createCredential.mockReset();
    mocks.createCredential.mockResolvedValue({ data: saved });
    mocks.updateCredential.mockReset();
    mocks.updateCredential.mockResolvedValue({ data: saved });
});

describe("CreateCredentialDialog creating a credential", () => {
    it("stays disabled until it has a name and an allowed URL", () => {
        render(<CreateCredentialDialog open onOpenChange={vi.fn()} />);

        type("Name *", "CRM key");
        type("Token", "secret");
        expect(button("Create").disabled).toBe(true);

        type("Allowed URL *", "   ");
        expect(button("Create").disabled).toBe(true);

        type("Allowed URL *", "https://api.example.com");
        expect(button("Create").disabled).toBe(false);
    });

    it.each([
        ["Bearer Token", "bearer_token", { Token: "secret" }, { token: "secret" }],
        [
            "API Key",
            "api_key",
            { "Header Name": "X-API-Key", "API Key": "secret" },
            { header_name: "X-API-Key", api_key: "secret" },
        ],
        [
            "Basic Auth",
            "basic_auth",
            { Username: "ana", Password: "secret" },
            { username: "ana", password: "secret" },
        ],
        [
            "Custom Header",
            "custom_header",
            { "Header Name": "X-Custom", "Header Value": "secret" },
            { header_name: "X-Custom", header_value: "secret" },
        ],
    ])("sends the secret of a %s and its allowed URL", async (typeName, credentialType, typed, credentialData) => {
        const onOpenChange = vi.fn();
        render(<CreateCredentialDialog open onOpenChange={onOpenChange} />);

        type("Name *", "CRM key");
        await chooseType(typeName);
        for (const [label, value] of Object.entries(typed)) type(label, value);
        type("Allowed URL *", "https://api.example.com/v1");
        fireEvent.click(button("Create"));

        await waitFor(() => expect(onOpenChange).toHaveBeenCalledWith(false));
        expect(mocks.createCredential).toHaveBeenCalledExactlyOnceWith({
            headers: { Authorization: "Bearer access-token" },
            body: {
                name: "CRM key",
                description: undefined,
                credential_type: credentialType,
                credential_data: credentialData,
                allowed_origin: "https://api.example.com/v1",
            },
        });
    });

    it("shows why the credential was refused and stays open", async () => {
        const onOpenChange = vi.fn();
        mocks.createCredential.mockResolvedValue({ error: { detail: "allowed_origin must be an http or https URL" } });
        render(<CreateCredentialDialog open onOpenChange={onOpenChange} />);

        type("Name *", "CRM key");
        type("Token", "secret");
        type("Allowed URL *", "ftp://example.com");
        fireEvent.click(button("Create"));

        await screen.findByText("allowed_origin must be an http or https URL");
        expect(onOpenChange).not.toHaveBeenCalled();
    });

    it("shows a validation error whose detail is a list", async () => {
        mocks.createCredential.mockResolvedValue({
            error: { detail: [{ type: "string_type", loc: ["body", "name"], msg: "Input should be a valid string" }] },
        });
        render(<CreateCredentialDialog open onOpenChange={vi.fn()} />);

        type("Name *", "CRM key");
        type("Token", "secret");
        type("Allowed URL *", "https://api.example.com");
        fireEvent.click(button("Create"));

        await screen.findByText("Input should be a valid string");
    });

    it("asks for the whole secret, but takes either half of a Basic Auth one", async () => {
        render(<CreateCredentialDialog open onOpenChange={vi.fn()} />);

        type("Name *", "CRM key");
        type("Allowed URL *", "https://api.example.com");
        expect(button("Create").disabled).toBe(true);

        await chooseType("API Key");
        type("API Key", "secret");
        expect(button("Create").disabled).toBe(true);

        await chooseType("Basic Auth");
        expect(button("Create").disabled).toBe(true);
        type("Username", "ana");
        fireEvent.click(button("Create"));
        await waitFor(() => expect(mocks.createCredential).toHaveBeenCalledOnce());
        expect(mocks.createCredential.mock.calls[0][0].body.credential_data).toEqual({ username: "ana", password: "" });
    });

    it("asks for no URL when there is nothing to send", async () => {
        render(<CreateCredentialDialog open onOpenChange={vi.fn()} />);

        type("Name *", "Public");
        await chooseType("No Authentication");
        expect(screen.queryByLabelText("Allowed URL *")).toBeNull();
        fireEvent.click(button("Create"));

        await waitFor(() => expect(mocks.createCredential).toHaveBeenCalledOnce());
        expect(mocks.createCredential.mock.calls[0][0].body).toEqual({ name: "Public", credential_type: "none", credential_data: {} });
    });
});

describe("CreateCredentialDialog saving a credential again", () => {
    const stored = {
        ...saved,
        description: "Production CRM",
        credential_type: "api_key",
        allowed_origin: null,
    };

    it("updates the same credential with the secret and the allowed URL typed", async () => {
        const onOpenChange = vi.fn();
        const onSaved = vi.fn();
        render(<CreateCredentialDialog open onOpenChange={onOpenChange} onSaved={onSaved} credential={stored} />);

        expect((screen.getByLabelText("Name *") as HTMLInputElement).value).toBe("CRM key");
        expect((screen.getByLabelText("Description") as HTMLInputElement).value).toBe("Production CRM");
        expect(screen.getByRole("combobox").textContent).toBe("API Key");
        expect(button("Save").disabled).toBe(true);

        type("Header Name", "X-API-Key");
        type("API Key", "secret");
        type("Allowed URL *", "https://api.example.com");
        fireEvent.click(button("Save"));

        await waitFor(() => expect(onOpenChange).toHaveBeenCalledWith(false));
        expect(mocks.updateCredential).toHaveBeenCalledExactlyOnceWith({
            headers: { Authorization: "Bearer access-token" },
            path: { credential_uuid: "cred-1" },
            body: {
                name: "CRM key",
                description: "Production CRM",
                credential_type: "api_key",
                credential_data: { header_name: "X-API-Key", api_key: "secret" },
                allowed_origin: "https://api.example.com",
            },
        });
        expect(mocks.createCredential).not.toHaveBeenCalled();
        expect(onSaved).toHaveBeenCalledExactlyOnceWith(saved);
    });

    it("shows why the credential was refused and stays open", async () => {
        const onOpenChange = vi.fn();
        mocks.updateCredential.mockResolvedValue({ error: {} });
        render(<CreateCredentialDialog open onOpenChange={onOpenChange} credential={stored} />);

        type("Header Name", "X-API-Key");
        type("API Key", "secret");
        type("Allowed URL *", "https://api.example.com");
        fireEvent.click(button("Save"));

        await screen.findByText("Failed to save credential");
        expect(onOpenChange).not.toHaveBeenCalled();
    });
});

describe("CreateCredentialDialog editing a credential that has its allowed URL", () => {
    const stored = { ...saved, description: "Production CRM" };

    it("changes the name and the description without asking for the secret or the URL", async () => {
        render(<CreateCredentialDialog open onOpenChange={vi.fn()} credential={stored} />);

        expect(screen.queryByLabelText("Token")).toBeNull();
        expect(screen.queryByLabelText("Allowed URL *")).toBeNull();
        type("Name *", "Sales CRM");
        type("Description", "");
        fireEvent.click(button("Save Changes"));

        await waitFor(() => expect(mocks.updateCredential).toHaveBeenCalledOnce());
        expect(mocks.updateCredential.mock.calls[0][0].body).toStrictEqual({ name: "Sales CRM", description: "" });
    });

    it("asks for the allowed URL again when the secret is replaced", async () => {
        render(<CreateCredentialDialog open onOpenChange={vi.fn()} credential={stored} />);

        fireEvent.click(screen.getByLabelText("Replace authentication details"));
        type("Token", "secret");
        expect(button("Save Changes").disabled).toBe(true);
        type("Allowed URL *", "https://crm.example.com");
        fireEvent.click(button("Save Changes"));

        await waitFor(() => expect(mocks.updateCredential).toHaveBeenCalledOnce());
        expect(mocks.updateCredential.mock.calls[0][0].body).toEqual({
            name: "CRM key",
            description: "Production CRM",
            credential_type: "bearer_token",
            credential_data: { token: "secret" },
            allowed_origin: "https://crm.example.com",
        });
    });
});
