"use client";

import { Loader2, PlusIcon, TriangleAlert } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { listCredentialsApiV1CredentialsGet } from "@/client";
import { CredentialResponse } from "@/client/types.gen";
import { CreateCredentialDialog } from "@/components/http/create-credential-dialog";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import {
    Select,
    SelectContent,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from "@/components/ui/select";
import { useAuth } from "@/lib/auth";

interface CredentialSelectorProps {
    value: string;
    onChange: (uuid: string) => void;
    disabled?: boolean;
    placeholder?: string;
    label?: string;
    description?: string;
    showLabel?: boolean;
}

/** The credentials of the organization, loaded on mount and again with `fetchCredentials`. */
function useCredentials() {
    const [credentials, setCredentials] = useState<CredentialResponse[]>([]);
    const [loading, setLoading] = useState(false);

    const fetchCredentials = useCallback(async () => {
        setLoading(true);
        try {
            const response = await listCredentialsApiV1CredentialsGet({});
            if (response.error) {
                console.error("Failed to fetch credentials:", response.error);
                setCredentials([]);
                return;
            }
            if (response.data) {
                setCredentials(response.data);
            }
        } catch (error) {
            console.error("Failed to fetch credentials:", error);
            setCredentials([]);
        } finally {
            setLoading(false);
        }
    }, []);

    useEffect(() => {
        fetchCredentials();
    }, [fetchCredentials]);

    return { credentials, loading, fetchCredentials };
}

/** A credential with a secret and no allowed origin is never sent. One of type none has no secret. */
const needsSavingAgain = (credential: CredentialResponse) =>
    credential.credential_type !== "none" && !credential.allowed_origin;

const credentialLabel = (credential: CredentialResponse) => {
    const note = needsSavingAgain(credential) ? "needs to be saved again" : credential.allowed_origin;
    return `${credential.name} (${credential.credential_type})${note ? ` · ${note}` : ""}`;
};

interface SaveAgainWarningProps {
    credential: CredentialResponse;
    disabled: boolean;
    onSaved: () => void;
}

function SaveAgainWarning({ credential, disabled, onSaved }: SaveAgainWarningProps) {
    const [isDialogOpen, setIsDialogOpen] = useState(false);

    return (
        <div className="flex items-center gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-900 dark:text-amber-200">
            <TriangleAlert className="h-4 w-4 shrink-0" />
            <p className="flex-1">
                This credential was saved without an allowed URL, so requests that use it are not sent.
            </p>
            <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => setIsDialogOpen(true)}
                disabled={disabled}
            >
                Save again
            </Button>
            <CreateCredentialDialog
                open={isDialogOpen}
                onOpenChange={setIsDialogOpen}
                onSaved={onSaved}
                credential={credential}
            />
        </div>
    );
}

export function CredentialSelector({
    value,
    onChange,
    disabled = false,
    placeholder = "No authentication",
    label = "Credential",
    description = "Select a credential for authentication, or leave empty for no auth.",
    showLabel = true,
}: CredentialSelectorProps) {
    useAuth();

    const { credentials, loading, fetchCredentials } = useCredentials();
    const [isAddDialogOpen, setIsAddDialogOpen] = useState(false);

    const handleCredentialCreated = async (credential: CredentialResponse) => {
        await fetchCredentials();
        onChange(credential.uuid);
    };

    const selected = credentials.find((cred) => cred.uuid === value);

    return (
        <div className="grid gap-2">
            {showLabel && (
                <>
                    <Label>{label}</Label>
                    {description && (
                        <Label className="text-xs text-muted-foreground">
                            {description}
                        </Label>
                    )}
                </>
            )}
            <div className="flex gap-2">
                <Select
                    value={value || "none"}
                    onValueChange={(v) => onChange(v === "none" ? "" : v)}
                    disabled={disabled || loading}
                >
                    <SelectTrigger className="flex-1 min-w-0">
                        {loading ? (
                            <div className="flex items-center gap-2">
                                <Loader2 className="h-4 w-4 animate-spin" />
                                <span>Loading...</span>
                            </div>
                        ) : (
                            <SelectValue placeholder={placeholder} />
                        )}
                    </SelectTrigger>
                    <SelectContent>
                        <SelectItem value="none">{placeholder}</SelectItem>
                        {credentials.map((cred) => (
                            <SelectItem key={cred.uuid} value={cred.uuid}>
                                {credentialLabel(cred)}
                            </SelectItem>
                        ))}
                    </SelectContent>
                </Select>
                <Button
                    variant="outline"
                    size="icon"
                    onClick={() => setIsAddDialogOpen(true)}
                    title="Add new credential"
                    disabled={disabled}
                >
                    <PlusIcon className="h-4 w-4" />
                </Button>
            </div>

            {selected && needsSavingAgain(selected) && (
                <SaveAgainWarning
                    key={selected.uuid}
                    credential={selected}
                    disabled={disabled}
                    onSaved={fetchCredentials}
                />
            )}

            {credentials.length === 0 && !loading && (
                <div className="p-3 border rounded-md bg-muted/20">
                    <p className="text-sm text-muted-foreground">
                        No credentials found. Click the + button to create one.
                    </p>
                </div>
            )}

            <CreateCredentialDialog
                open={isAddDialogOpen}
                onOpenChange={setIsAddDialogOpen}
                onSaved={handleCredentialCreated}
            />
        </div>
    );
}
