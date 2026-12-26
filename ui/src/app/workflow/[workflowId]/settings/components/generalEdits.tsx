import { useMemo } from "react";

import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
    buildConfigurationPatch,
    getAtPath,
    hasPath,
    isPatchEmpty,
    type LeafPath,
} from "@/lib/workflowConfigurationLeaves";
import type {
    AmbientNoiseConfiguration,
    CallDispositionOption,
    ExternalPBXFieldMapping,
    TurnStartStrategy,
    TurnStopStrategy,
    WorkflowConfigurationState,
} from "@/types/workflow-configurations";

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

// Empty means "inherit"; any value present must satisfy the schema's gt=0.
export const isUserTurnStopTimeoutValid = (value: number | undefined) => value === undefined || value > 0;

export function UserTurnStopTimeoutField({
    value,
    onChange,
    configuration,
}: {
    value: number | undefined;
    onChange: (value: number | undefined) => void;
    configuration: WorkflowConfigurationState;
}) {
    const { base } = configuration;
    return (
        <div className="space-y-2">
            <Label htmlFor="user_turn_stop_timeout" className="text-xs">
                User Turn Stop Timeout (seconds)
            </Label>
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

interface GeneralForm {
    name: string;
    workflowName: string;
    ambientNoiseConfig: AmbientNoiseConfiguration;
    maxCallDuration: number;
    maxUserIdleTimeout: number;
    userTurnStopTimeout: number | undefined;
    smartTurnStopSecs: number;
    turnStartStrategy: TurnStartStrategy;
    turnStartMinWords: number;
    turnStopStrategy: TurnStopStrategy;
    contextCompactionEnabled: boolean;
    ttsCacheEnabled: boolean;
    normalizedCallDispositions: CallDispositionOption[];
    includeTranscriptEndTimestamps: boolean;
    externalPbxFieldMappings: ExternalPBXFieldMapping[];
    externalPbxLeadHeaders: string[];
}

/** What a save of the general form would send, and whether there is anything to save. */
export function useGeneralEdits(
    configuration: WorkflowConfigurationState,
    externalPbxIntegrationsEnabled: boolean,
    {
        name,
        workflowName,
        ambientNoiseConfig,
        maxCallDuration,
        maxUserIdleTimeout,
        userTurnStopTimeout,
        smartTurnStopSecs,
        turnStartStrategy,
        turnStartMinWords,
        turnStopStrategy,
        contextCompactionEnabled,
        ttsCacheEnabled,
        normalizedCallDispositions,
        includeTranscriptEndTimestamps,
        externalPbxFieldMappings,
        externalPbxLeadHeaders,
    }: GeneralForm,
) {
    const { effective } = configuration;
    const leaves = useMemo(() => {
        const list: Array<{ path: LeafPath; value: unknown }> = [
            { path: GENERAL_LEAVES.ambientEnabled, value: ambientNoiseConfig.enabled },
            { path: GENERAL_LEAVES.ambientVolume, value: ambientNoiseConfig.volume },
            { path: GENERAL_LEAVES.ambientStorageKey, value: ambientNoiseConfig.storage_key },
            { path: GENERAL_LEAVES.ambientStorageBackend, value: ambientNoiseConfig.storage_backend },
            { path: GENERAL_LEAVES.ambientOriginalFilename, value: ambientNoiseConfig.original_filename },
            { path: GENERAL_LEAVES.maxCallDuration, value: maxCallDuration },
            { path: GENERAL_LEAVES.maxUserIdleTimeout, value: maxUserIdleTimeout },
            { path: GENERAL_LEAVES.userTurnStopTimeout, value: userTurnStopTimeout },
            { path: GENERAL_LEAVES.smartTurnStopSecs, value: smartTurnStopSecs },
            { path: GENERAL_LEAVES.turnStartStrategy, value: turnStartStrategy },
            { path: GENERAL_LEAVES.turnStartMinWords, value: turnStartMinWords },
            { path: GENERAL_LEAVES.turnStopStrategy, value: turnStopStrategy },
            { path: GENERAL_LEAVES.contextCompactionEnabled, value: contextCompactionEnabled },
            { path: GENERAL_LEAVES.ttsCacheEnabled, value: ttsCacheEnabled },
            { path: GENERAL_LEAVES.callDispositions, value: normalizedCallDispositions },
            { path: GENERAL_LEAVES.transcriptEndTimestamps, value: includeTranscriptEndTimestamps },
        ];
        // Not inheritable and hidden while the integration is off: absent in the
        // request means "unchanged" server-side (spec §18), so they only travel
        // when edited here.
        if (externalPbxIntegrationsEnabled) {
            list.push(
                { path: GENERAL_LEAVES.externalPbxFieldMappings, value: externalPbxFieldMappings },
                { path: GENERAL_LEAVES.externalPbxLeadHeaders, value: externalPbxLeadHeaders.map((field) => field.trim()) },
            );
        }
        return list;
    }, [
        ambientNoiseConfig,
        maxCallDuration,
        maxUserIdleTimeout,
        userTurnStopTimeout,
        smartTurnStopSecs,
        turnStartStrategy,
        turnStartMinWords,
        turnStopStrategy,
        contextCompactionEnabled,
        ttsCacheEnabled,
        normalizedCallDispositions,
        includeTranscriptEndTimestamps,
        externalPbxFieldMappings,
        externalPbxLeadHeaders,
        externalPbxIntegrationsEnabled,
    ]);

    const patch = useMemo(
        () => buildConfigurationPatch(effective, configuration.own, leaves),
        [effective, configuration.own, leaves],
    );
    const isDirty = name !== workflowName || !isPatchEmpty(patch);
    return { patch, isDirty };
}

export function UnsavedChangesHint({ isDirty }: { isDirty: boolean }) {
    return isDirty ? <span className="text-xs text-muted-foreground">Unsaved changes</span> : null;
}
