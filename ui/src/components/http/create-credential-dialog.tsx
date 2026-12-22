"use client";

import { AlertCircle, Loader2 } from "lucide-react";
import { type Dispatch, type SetStateAction, useState } from "react";

import { createCredentialApiV1CredentialsPost } from "@/client";
import { CredentialResponse, WebhookCredentialType } from "@/client/types.gen";
import { Button } from "@/components/ui/button";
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
import { useAuth } from "@/lib/auth";

interface CreateCredentialDialogProps {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    onCreated?: (credential: CredentialResponse) => void;
}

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

export function CreateCredentialDialog({
    open,
    onOpenChange,
    onCreated,
}: CreateCredentialDialogProps) {
    const { getAccessToken } = useAuth();

    const [name, setName] = useState("");
    const [description, setDescription] = useState("");
    const [credentialType, setCredentialType] = useState<WebhookCredentialType>("bearer_token");
    const [credentialData, setCredentialData] = useState<Record<string, string>>({});
    const [allowedOrigin, setAllowedOrigin] = useState("");
    const [isCreating, setIsCreating] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const handleCreate = async () => {
        if (!name.trim() || !allowedOrigin.trim()) return;

        setIsCreating(true);
        setError(null);

        try {
            const accessToken = await getAccessToken();
            const response = await createCredentialApiV1CredentialsPost({
                headers: { Authorization: `Bearer ${accessToken}` },
                body: {
                    name,
                    description: description || undefined,
                    credential_type: credentialType,
                    credential_data: credentialData,
                    allowed_origin: allowedOrigin,
                },
            });

            if (response.error) {
                const errorDetail = (response.error as { detail?: string })?.detail
                    || "Failed to create credential";
                setError(errorDetail);
                return;
            }

            if (response.data) {
                onCreated?.(response.data);
                handleClose();
            }
        } catch (err) {
            console.error("Failed to create credential:", err);
            setError(
                err instanceof Error ? err.message : "An unexpected error occurred"
            );
        } finally {
            setIsCreating(false);
        }
    };

    const handleClose = () => {
        onOpenChange(false);
        // Reset form
        setName("");
        setDescription("");
        setCredentialType("bearer_token");
        setCredentialData({});
        setAllowedOrigin("");
        setError(null);
    };

    const handleOpenChange = (newOpen: boolean) => {
        if (!newOpen) {
            setError(null);
        }
        onOpenChange(newOpen);
    };

    return (
        <Dialog open={open} onOpenChange={handleOpenChange}>
            <DialogContent className="sm:max-w-md">
                <DialogHeader>
                    <DialogTitle>Add Credential</DialogTitle>
                    <DialogDescription>
                        Create a new credential for authentication.
                    </DialogDescription>
                </DialogHeader>

                {error && (
                    <div className="flex items-start gap-2 p-3 text-sm text-red-600 bg-red-50 border border-red-200 rounded-md">
                        <AlertCircle className="h-4 w-4 mt-0.5 flex-shrink-0" />
                        <span>{error}</span>
                    </div>
                )}

                <div className="space-y-4 py-4">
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
                        <Label>Credential Type</Label>
                        <Select
                            value={credentialType}
                            onValueChange={(v) => {
                                setCredentialType(v as WebhookCredentialType);
                                setCredentialData({});
                            }}
                        >
                            <SelectTrigger>
                                <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                                <SelectItem value="bearer_token">Bearer Token</SelectItem>
                                <SelectItem value="api_key">API Key</SelectItem>
                                <SelectItem value="basic_auth">Basic Auth</SelectItem>
                                <SelectItem value="custom_header">Custom Header</SelectItem>
                            </SelectContent>
                        </Select>
                    </div>

                    <SecretFields
                        fields={getCredentialDataFields(credentialType)}
                        values={credentialData}
                        onValuesChange={setCredentialData}
                        allowedOrigin={allowedOrigin}
                        onAllowedOriginChange={setAllowedOrigin}
                    />
                </div>

                <DialogFooter>
                    <Button
                        variant="outline"
                        onClick={handleClose}
                        disabled={isCreating}
                    >
                        Cancel
                    </Button>
                    <Button
                        onClick={handleCreate}
                        disabled={!name.trim() || !allowedOrigin.trim() || isCreating}
                    >
                        {isCreating ? (
                            <>
                                <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                                Creating...
                            </>
                        ) : (
                            "Create"
                        )}
                    </Button>
                </DialogFooter>
            </DialogContent>
        </Dialog>
    );
}
