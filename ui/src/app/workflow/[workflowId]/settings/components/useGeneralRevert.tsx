import { type Dispatch, type SetStateAction, useState } from "react";

import { getAtPath, leafKey, type LeafPath } from "@/lib/workflowConfigurationLeaves";
import {
    type AmbientNoiseConfiguration,
    type CallDispositionOption,
    coerceTurnStartStrategy,
    type TurnStartStrategy,
    type TurnStopStrategy,
    type WorkflowConfigurations,
    type WorkflowConfigurationState,
} from "@/types/workflow-configurations";

import { type CallDispositionRow, createCallDispositionRows } from "./CallDispositionEditor";
import { GENERAL_LEAVES } from "./generalEdits";
import { InheritedBadge } from "./InheritedBadge";

type Setter<T> = Dispatch<SetStateAction<T>>;

/** The setters of the General form's inheritable controls. */
export interface GeneralSetters {
    setAmbientNoiseConfig: Setter<AmbientNoiseConfiguration>;
    setMaxCallDuration: Setter<number>;
    setMaxUserIdleTimeout: Setter<number>;
    setUserTurnStopTimeout: Setter<number | undefined>;
    setSmartTurnStopSecs: Setter<number>;
    setTurnStartStrategy: Setter<TurnStartStrategy>;
    setTurnStartMinWords: Setter<number>;
    setTurnStopStrategy: Setter<TurnStopStrategy>;
    setContextCompactionEnabled: Setter<boolean>;
    setTtsCacheEnabled: Setter<boolean>;
    setCallDispositionRows: Setter<CallDispositionRow[]>;
    setIncludeTranscriptEndTimestamps: Setter<boolean>;
}

type LeafName = keyof typeof GENERAL_LEAVES;

const CUSTOM_AUDIO_LEAVES = [
    GENERAL_LEAVES.ambientStorageKey,
    GENERAL_LEAVES.ambientStorageBackend,
    GENERAL_LEAVES.ambientOriginalFilename,
];

/** How each inheritable control takes the value of the organization's layer. */
const controls = (base: WorkflowConfigurations, set: GeneralSetters): Partial<Record<LeafName, (value: never) => void>> => ({
    maxCallDuration: set.setMaxCallDuration,
    maxUserIdleTimeout: set.setMaxUserIdleTimeout,
    userTurnStopTimeout: set.setUserTurnStopTimeout,
    smartTurnStopSecs: set.setSmartTurnStopSecs,
    turnStartStrategy: (value) => set.setTurnStartStrategy(coerceTurnStartStrategy(String(value))),
    turnStartMinWords: set.setTurnStartMinWords,
    turnStopStrategy: set.setTurnStopStrategy,
    contextCompactionEnabled: (value) => set.setContextCompactionEnabled(Boolean(value)),
    ttsCacheEnabled: (value) => set.setTtsCacheEnabled(Boolean(value)),
    transcriptEndTimestamps: (value) => set.setIncludeTranscriptEndTimestamps(Boolean(value)),
    callDispositions: (value?: CallDispositionOption[]) => set.setCallDispositionRows(createCallDispositionRows(value ?? [])),
    ambientEnabled: (value) => set.setAmbientNoiseConfig((prev) => ({ ...prev, enabled: Boolean(value) })),
    ambientVolume: (volume: number) => set.setAmbientNoiseConfig((prev) => ({ ...prev, volume })),
    ambientStorageKey: () => set.setAmbientNoiseConfig((prev) => ({
        ...prev,
        storage_key: base.ambient_noise_configuration?.storage_key,
        storage_backend: base.ambient_noise_configuration?.storage_backend,
        original_filename: base.ambient_noise_configuration?.original_filename,
    })),
});

/**
 * The leaves waiting to go back to the organization value: a save sends them as
 * `unset`. Editing one again takes it off the list.
 */
function useRevertedLeaves() {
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

/** The way back to the organization value for the General form. */
export function useGeneralRevert(configuration: WorkflowConfigurationState, setters: GeneralSetters) {
    const { reverted, revert, unrevert } = useRevertedLeaves();

    // Shows the organization value of a leaf and marks it for `unset` on save.
    const revertLeaf = (path: LeafPath) => {
        const name = (Object.keys(GENERAL_LEAVES) as LeafName[]).find((key) => leafKey(GENERAL_LEAVES[key]) === leafKey(path));
        const show = name && controls(configuration.base, setters)[name];
        (show as ((value: unknown) => void) | undefined)?.(getAtPath(configuration.base, path));
        // The three custom-audio leaves travel together.
        revert(...(name === "ambientStorageKey" ? CUSTOM_AUDIO_LEAVES : [path]));
    };

    return {
        reverted,
        /** A control's change handler: an edit of the leaf cancels its pending revert. */
        edit: <T,>(path: LeafPath, setter: (value: T) => void) => (value: T) => {
            unrevert(path);
            setter(value);
        },
        unrevertAmbientAudio: () => unrevert(...CUSTOM_AUDIO_LEAVES),
        badge: (path: LeafPath, formatBase?: (value: unknown) => string) => (
            <InheritedBadge path={path} configuration={configuration} reverted={reverted} onRevert={revertLeaf} formatBase={formatBase} />
        ),
    };
}
