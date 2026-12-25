"use client";

import { AlertCircle, Loader2 } from "lucide-react";
import { type Dispatch, type SetStateAction, useState } from "react";

import {
    createCredentialApiV1CredentialsPost,
    updateCredentialApiV1CredentialsCredentialUuidPut,
} from "@/client";
import {
    CredentialResponse,
    WebhookCredentialType,
} from "@/client/types.gen";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
    Dialog,
    DialogContent,
    DialogDescription,
    DialogFooter,
    DialogHeader,
    DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
    Select,
    SelectContent,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from "@/components/ui/select";
import { detailFromError } from "@/lib/apiError";
import { useAuth } from "@/lib/auth";

interface CreateCredentialDialogProps {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    onSaved?: (credential: CredentialResponse) => void;
    /** Edits this credential instead of creating one. Its secret is never returned, so replacing it means typing it again. */
    credential?: CredentialResponse;
}

const CREATE_TEXT = {
    title: "Add Credential",
    description: "Create a new credential for authentication.",
    submit: "Create",
    submitting: "Creating...",
    failure: "Failed to create credential",
};

const SAVE_AGAIN_TEXT = {
    title: "Save Credential Again",
    description: "Type the secret again and the URL it may be sent to. Everything that uses this credential keeps using it.",
    submit: "Save",
    submitting: "Saving...",
    failure: "Failed to save credential",
};

const EDIT_TEXT = {
    title: "Edit Credential",
    description: "Update this credential. Changes apply everywhere it is used.",
    submit: "Save Changes",
    submitting: "Saving...",
    failure: "Failed to save credential",
};

interface CredentialField {
    key: string;
    label: string;
    placeholder: string;
    isSecret?: boolean;
}

const getCredentialDataFields = (type: WebhookCredentialType): CredentialField[] => {
    switch (type) {
        case "api_key":
            return [
                { key: "header_name", label: "Header Name", placeholder: "X-API-Key" },
                { key: "api_key", label: "API Key", placeholder: "your-api-key", isSecret: true },
            ];
        case "bearer_token":
            return [
                { key: "token", label: "Token", placeholder: "your-bearer-token", isSecret: true },
            ];
        case "basic_auth":
            return [
                { key: "username", label: "Username", placeholder: "username" },
                { key: "password", label: "Password", placeholder: "password", isSecret: true },
            ];
        case "custom_header":
            return [
                { key: "header_name", label: "Header Name", placeholder: "X-Custom-Header" },
                { key: "header_value", label: "Header Value", placeholder: "header-value", isSecret: true },
            ];
        default:
            return [];
    }
};

interface SecretFieldsProps {
    fields: CredentialField[];
    values: Record<string, string>;
    onValuesChange: Dispatch<SetStateAction<Record<string, string>>>;
    allowedOrigin: string;
    onAllowedOriginChange: (value: string) => void;
}

/** The secret of the chosen type, and the URL it may be sent to. */
function SecretFields({
    fields,
    values,
    onValuesChange,
    allowedOrigin,
    onAllowedOriginChange,
}: SecretFieldsProps) {
    return (
        <>
            {fields.map((field) => (
                <div key={field.key} className="grid gap-2">
                    <Label htmlFor={`cred-${field.key}`}>{field.label}</Label>
                    <Input
                        id={`cred-${field.key}`}
                        type={field.isSecret ? "password" : "text"}
                        autoComplete="off"
                        value={values[field.key] || ""}
                        onChange={(e) =>
                            onValuesChange((prev) => ({
                                ...prev,
                                [field.key]: e.target.value,
                            }))
                        }
                        placeholder={field.placeholder}
                    />
                </div>
            ))}

            <div className="grid gap-2">
                <Label htmlFor="cred-allowed-origin">Allowed URL *</Label>
                <Input
                    id="cred-allowed-origin"
                    value={allowedOrigin}
                    onChange={(e) => onAllowedOriginChange(e.target.value)}
                    placeholder="https://api.example.com"
                />
                <p className="text-xs text-muted-foreground">
                    The credential is only sent to this scheme, host and port.
                </p>
            </div>
        </>
    );
}

/** A credential with a secret and no allowed origin is never sent. One of type none has no secret. */
const needsSavingAgain = (credential: CredentialResponse) =>
    credential.credential_type !== "none" && !credential.allowed_origin;

const dialogText = (credential?: CredentialResponse) => {
    if (!credential) return CREATE_TEXT;
    return needsSavingAgain(credential) ? SAVE_AGAIN_TEXT : EDIT_TEXT;
};

/** Whether the secret typed is one the server takes: every field, or for Basic Auth either of the two. */
const isSecretComplete = (type: WebhookCredentialType, values: Record<string, string>) => {
    const typed = getCredentialDataFields(type).map((field) => Boolean(values[field.key]?.trim()));
    return type === "basic_auth" ? typed.some(Boolean) : typed.every(Boolean);
};

/** A typed secret is only worth saving with the URL it may be sent to. */
const isAuthenticationComplete = (type: WebhookCredentialType, values: Record<string, string>, allowedOrigin: string) =>
    Boolean(allowedOrigin.trim()) && isSecretComplete(type, values);

export function CreateCredentialDialog(props: CreateCredentialDialogProps) {
    // Unmount the form on close so secrets and errors never survive reopening.
    return props.open ? <CredentialDialogForm key={props.credential?.uuid ?? "new"} {...props} /> : null;
}

function CredentialDialogForm({
    open,
    onOpenChange,
    onSaved,
    credential,
}: CreateCredentialDialogProps) {
    const { getAccessToken } = useAuth();
    const text = dialogText(credential);

    const [name, setName] = useState(credential?.name ?? "");
    const [description, setDescription] = useState(credential?.description ?? "");
    const [credentialType, setCredentialType] = useState(
        (credential?.credential_type ?? "bearer_token") as WebhookCredentialType
    );
    const [credentialData, setCredentialData] = useState<Record<string, string>>({});
    const [allowedOrigin, setAllowedOrigin] = useState("");
    const [replaceAuthentication, setReplaceAuthentication] = useState(
        credential !== undefined && needsSavingAgain(credential)
    );
    const [isSaving, setIsSaving] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const fields = getCredentialDataFields(credentialType);
    const needsAuthentication = !credential || replaceAuthentication;
    const hasSecret = credentialType !== "none";
    const canSave = Boolean(name.trim()) && (
        !needsAuthentication || !hasSecret ||
        isAuthenticationComplete(credentialType, credentialData, allowedOrigin)
    );

    const handleSave = async () => {
        if (!canSave || isSaving) return;

        setIsSaving(true);
        setError(null);

        try {
            const headers = { Authorization: `Bearer ${await getAccessToken()}` };
            const metadata = { name: name.trim(), description: description.trim() };
            const authentication = {
                credential_type: credentialType,
                credential_data: Object.fromEntries(fields.map(({ key }) => [key, credentialData[key] ?? ""])),
                allowed_origin: hasSecret ? allowedOrigin : undefined,
            };
            const response = credential
                ? await updateCredentialApiV1CredentialsCredentialUuidPut({
                    headers,
                    path: { credential_uuid: credential.uuid },
                    body: { ...metadata, ...(replaceAuthentication ? authentication : {}) },
                })
                : await createCredentialApiV1CredentialsPost({
                    headers,
                    body: { ...metadata, ...authentication, description: metadata.description || undefined },
                });

            if (response.error) {
                setError(detailFromError(response.error, text.failure));
                return;
            }

            if (response.data) {
                onSaved?.(response.data);
                onOpenChange(false);
            }
        } catch (err) {
            console.error(`${text.failure}:`, err);
            setError(
                err instanceof Error ? err.message : "An unexpected error occurred"
            );
        } finally {
            setIsSaving(false);
        }
    };

    const handleOpenChange = (newOpen: boolean) => {
        if (!isSaving) onOpenChange(newOpen);
    };

    return (
        <Dialog open={open} onOpenChange={handleOpenChange}>
            <DialogContent className="max-h-[90dvh] overflow-y-auto sm:max-w-md">
                <DialogHeader>
                    <DialogTitle>{text.title}</DialogTitle>
                    <DialogDescription>{text.description}</DialogDescription>
                </DialogHeader>

                {error && (
                    <div role="alert" className="flex items-start gap-2 p-3 text-sm text-destructive bg-destructive/10 border border-destructive/20 rounded-md">
                        <AlertCircle className="h-4 w-4 mt-0.5 flex-shrink-0" />
                        <span>{error}</span>
                    </div>
                )}

                <fieldset disabled={isSaving} className="min-w-0 space-y-4 py-4">
                    <div className="grid gap-2">
                        <Label htmlFor="cred-name">Name *</Label>
                        <Input
                            id="cred-name"
                            value={name}
                            onChange={(e) => setName(e.target.value)}
                            placeholder="My API Key"
                        />
                    </div>

                    <div className="grid gap-2">
                        <Label htmlFor="cred-description">Description</Label>
                        <Input
                            id="cred-description"
                            value={description}
                            onChange={(e) => setDescription(e.target.value)}
                            placeholder="Optional description"
                        />
                    </div>

                    <div className="grid gap-2">
                        <Label htmlFor="cred-type">Credential Type</Label>
                        <Select
                            disabled={!!credential || isSaving}
                            value={credentialType}
                            onValueChange={(v) => {
                                setCredentialType(v as WebhookCredentialType);
                                setCredentialData({});
                            }}
                        >
                            <SelectTrigger id="cred-type" className="w-full">
                                <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                                <SelectItem value="none">No Authentication</SelectItem>
                                <SelectItem value="bearer_token">Bearer Token</SelectItem>
                                <SelectItem value="api_key">API Key</SelectItem>
                                <SelectItem value="basic_auth">Basic Auth</SelectItem>
                                <SelectItem value="custom_header">Custom Header</SelectItem>
                            </SelectContent>
                        </Select>
                    </div>

                    {credential && hasSecret && (
                        <div className="space-y-2">
                            <div className="flex items-center gap-2">
                                <Checkbox
                                    id="replace-authentication"
                                    checked={replaceAuthentication}
                                    onCheckedChange={(checked) => {
                                        setReplaceAuthentication(checked === true);
                                        setCredentialData({});
                                        setAllowedOrigin("");
                                    }}
                                />
                                <Label htmlFor="replace-authentication">Replace authentication details</Label>
                            </div>
                            <p className="text-xs text-muted-foreground">
                                Saved values are hidden. Leave this unchecked to keep them.
                            </p>
                        </div>
                    )}

                    {needsAuthentication && hasSecret && (
                        <SecretFields
                            fields={fields}
                            values={credentialData}
                            onValuesChange={setCredentialData}
                            allowedOrigin={allowedOrigin}
                            onAllowedOriginChange={setAllowedOrigin}
                        />
                    )}
                </fieldset>

                <DialogFooter>
                    <Button
                        variant="outline"
                        onClick={() => onOpenChange(false)}
                        disabled={isSaving}
                    >
                        Cancel
                    </Button>
                    <Button
                        onClick={handleSave}
                        disabled={!canSave || isSaving}
                    >
                        {isSaving ? (
                            <>
                                <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                                {text.submitting}
                            </>
                        ) : (
                            text.submit
                        )}
                    </Button>
                </DialogFooter>
            </DialogContent>
        </Dialog>
    );
}
