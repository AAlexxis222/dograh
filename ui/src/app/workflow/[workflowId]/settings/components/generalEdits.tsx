import { useState } from "react";

import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
    buildConfigurationPatch,
    type ConfigurationPatch,
    getAtPath,
    hasPath,
    isPatchEmpty,
    leafKey,
    type LeafPath,
} from "@/lib/workflowConfigurationLeaves";
import type { WorkflowConfigurationState } from "@/types/workflow-configurations";

// Every configuration leaf this section owns. A save carries only the ones the
// user edited, never the whole materialised document.
export const GENERAL_LEAVES = {
    ambientEnabled: ["ambient_noise_configuration", "enabled"],
    ambientVolume: ["ambient_noise_configuration", "volume"],
    ambientStorageKey: ["ambient_noise_configuration", "storage_key"],
    ambientStorageBackend: ["ambient_noise_configuration", "storage_backend"],
    ambientOriginalFilename: ["ambient_noise_configuration", "original_filename"],
    maxCallDuration: ["max_call_duration"],
    maxUserIdleTimeout: ["max_user_idle_timeout"],
    userTurnStopTimeout: ["user_turn_stop_timeout"],
    smartTurnStopSecs: ["smart_turn_stop_secs"],
    turnStartStrategy: ["turn_start_strategy"],
    turnStartMinWords: ["turn_start_min_words"],
    turnStopStrategy: ["turn_stop_strategy"],
    contextCompactionEnabled: ["context_compaction_enabled"],
    ttsCacheEnabled: ["tts_cache_enabled"],
    callDispositions: ["call_dispositions"],
    transcriptEndTimestamps: ["transcript_configuration", "include_end_timestamps"],
    externalPbxFieldMappings: ["external_pbx_field_mappings"],
    externalPbxLeadHeaders: ["external_pbx_lead_headers"],
} as const satisfies Record<string, LeafPath>;

// The organization's dispositions are a list of objects; JSON inside a link
// label is unreadable, so the badge says how many would be inherited.
export const formatCallDispositionsBase = (value: unknown): string =>
    Array.isArray(value) ? `${value.length} option${value.length === 1 ? "" : "s"}` : String(value);

/**
 * The leaves waiting to go back to the organization value: a save sends them as
 * `unset`. Editing one again takes it off the list.
 */
export function useRevertedLeaves() {
    const [reverted, setReverted] = useState<ReadonlySet<string>>(() => new Set());
    return {
        reverted,
        revert: (...paths: LeafPath[]) => setReverted((prev) => new Set([...prev, ...paths.map(leafKey)])),
        unrevert: (...paths: LeafPath[]) => setReverted((prev) => {
            const keys = paths.map(leafKey);
            return new Set([...prev].filter((key) => !keys.includes(key)));
        }),
    };
}

// Empty means "inherit"; any value present must satisfy the schema's gt=0.
export const isUserTurnStopTimeoutValid = (value: number | undefined) => value === undefined || value > 0;

export function UserTurnStopTimeoutField({
    value,
    onChange,
    configuration,
    badge,
}: {
    value: number | undefined;
    onChange: (value: number | undefined) => void;
    configuration: WorkflowConfigurationState;
    badge?: React.ReactNode;
}) {
    const { base } = configuration;
    return (
        <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-x-2">
                <Label htmlFor="user_turn_stop_timeout" className="text-xs">
                    User Turn Stop Timeout (seconds)
                </Label>
                {badge}
            </div>
            <Input
                id="user_turn_stop_timeout"
                type="number"
                step={0.1}
                placeholder="Platform default"
                value={value ?? ""}
                onChange={(e) => {
                    if (e.target.value !== "") {
                        onChange(Number(e.target.value));
                        return;
                    }
                    // Emptying a leaf the workflow does not store cannot
                    // unset anything; show the inherited value instead.
                    onChange(
                        hasPath(configuration.own, GENERAL_LEAVES.userTurnStopTimeout)
                            ? undefined
                            : getAtPath(base, GENERAL_LEAVES.userTurnStopTimeout) as number | undefined,
                    );
                }}
            />
            <p className="text-xs text-muted-foreground">
                Seconds of silence after which the user turn ends when no turn signal arrives. Leave empty to inherit.
            </p>
            {!isUserTurnStopTimeoutValid(value) && (
                <p className="text-xs text-destructive">Must be greater than 0.</p>
            )}
        </div>
    );
}

/** The value the form holds for each leaf of the section. */
export type GeneralForm = Record<keyof typeof GENERAL_LEAVES, unknown>;

// Not inheritable and hidden while the integration is off: absent in the
// request means "unchanged" server-side (spec §18), so they only travel
// when edited here.
const EXTERNAL_PBX_KEYS = ["externalPbxFieldMappings", "externalPbxLeadHeaders"];

/** Why a rename is refused, in the header and in this form. */
export const EMPTY_NAME_ERROR = "Name cannot be empty";

export function EmptyNameError({ isNameValid }: { isNameValid: boolean }) {
    return isNameValid ? null : <p className="text-xs text-destructive" role="alert">{EMPTY_NAME_ERROR}</p>;
}

/**
 * The agent name in the form. It follows the current one until the user types
 * another: a rename made in the editor's header shows in the field, and a save,
 * which sends `editedName` only, does not revert it.
 */
export function useAgentName(workflowName: string) {
    const [edited, setEdited] = useState<string | null>(null);
    return {
        name: edited ?? workflowName,
        editedName: edited ?? undefined,
        isNameValid: edited === null || edited.trim() !== "",
        setName: (name: string) => setEdited(name === workflowName ? null : name),
        followCurrentName: () => setEdited(null),
    };
}

/** What a save of the general form would send. */
export function generalPatch(
    configuration: WorkflowConfigurationState,
    externalPbxIntegrationsEnabled: boolean,
    form: GeneralForm,
    reverted?: ReadonlySet<string>,
): ConfigurationPatch {
    const leaves = (Object.keys(GENERAL_LEAVES) as Array<keyof typeof GENERAL_LEAVES>)
        .filter((key) => externalPbxIntegrationsEnabled || !EXTERNAL_PBX_KEYS.includes(key))
        .map((key) => ({ path: GENERAL_LEAVES[key], value: form[key] }));
    return buildConfigurationPatch(configuration.effective, configuration.own, leaves, reverted);
}

export const hasGeneralEdits = (patch: ConfigurationPatch, editedName: string | undefined): boolean =>
    editedName !== undefined || !isPatchEmpty(patch);

export function UnsavedChangesHint({ isDirty }: { isDirty: boolean }) {
    return isDirty ? <span className="text-xs text-muted-foreground">Unsaved changes</span> : null;
}
