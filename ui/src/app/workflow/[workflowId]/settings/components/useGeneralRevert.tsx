import { type Dispatch, type SetStateAction, useRef, useState } from "react";

import { applyConfigurationPatch, type ConfigurationPatch, hasPath, leafKey, type LeafPath } from "@/lib/workflowConfigurationLeaves";
import {
    type AmbientNoiseConfiguration,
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

/**
 * The leaves with a badge of their own. The other two of the custom audio travel
 * with its key; the External PBX ones cannot be inherited.
 */
type InheritableLeaf = Exclude<
    keyof typeof GENERAL_LEAVES,
    "ambientStorageBackend" | "ambientOriginalFilename" | "externalPbxFieldMappings" | "externalPbxLeadHeaders"
>;

const CUSTOM_AUDIO_LEAVES = [
    GENERAL_LEAVES.ambientStorageKey,
    GENERAL_LEAVES.ambientStorageBackend,
    GENERAL_LEAVES.ambientOriginalFilename,
];

/** How each inheritable control takes the value of the organization's layer; a leaf without an entry does not compile. */
const controls = (base: WorkflowConfigurations, set: GeneralSetters): Record<InheritableLeaf, () => void> => ({
    maxCallDuration: () => set.setMaxCallDuration(base.max_call_duration),
    maxUserIdleTimeout: () => set.setMaxUserIdleTimeout(base.max_user_idle_timeout),
    userTurnStopTimeout: () => set.setUserTurnStopTimeout(base.user_turn_stop_timeout),
    smartTurnStopSecs: () => set.setSmartTurnStopSecs(base.smart_turn_stop_secs),
    turnStartStrategy: () => set.setTurnStartStrategy(coerceTurnStartStrategy(base.turn_start_strategy)),
    turnStartMinWords: () => set.setTurnStartMinWords(base.turn_start_min_words),
    turnStopStrategy: () => set.setTurnStopStrategy(base.turn_stop_strategy),
    contextCompactionEnabled: () => set.setContextCompactionEnabled(Boolean(base.context_compaction_enabled)),
    ttsCacheEnabled: () => set.setTtsCacheEnabled(Boolean(base.tts_cache_enabled)),
    transcriptEndTimestamps: () => set.setIncludeTranscriptEndTimestamps(Boolean(base.transcript_configuration?.include_end_timestamps)),
    callDispositions: () => set.setCallDispositionRows(createCallDispositionRows(base.call_dispositions ?? [])),
    ambientEnabled: () => set.setAmbientNoiseConfig((prev) => ({ ...prev, enabled: Boolean(base.ambient_noise_configuration?.enabled) })),
    ambientVolume: () => set.setAmbientNoiseConfig((prev) => ({ ...prev, volume: base.ambient_noise_configuration?.volume })),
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
    // How many times the audio went back: an upload begun before the last one is dropped.
    const audioReverts = useRef(0);

    // Shows the organization value of a leaf and marks it for `unset` on save.
    const revertLeaf = (name: InheritableLeaf) => {
        controls(configuration.base, setters)[name]();
        revert(GENERAL_LEAVES[name]);
    };

    // The three custom-audio leaves travel together. One the workflow does not
    // store has nothing to unset: the control only drops an unsaved upload.
    const revertAudio = () => {
        audioReverts.current += 1;
        controls(configuration.base, setters).ambientStorageKey();
        revert(...CUSTOM_AUDIO_LEAVES.filter((path) => hasPath(configuration.own, path)));
    };

    return {
        reverted,
        /** A control's change handler: an edit of the leaf cancels its pending revert. */
        edit: <T,>(name: InheritableLeaf, setter: (value: T) => void) => (value: T) => {
            unrevert(GENERAL_LEAVES[name]);
            setter(value);
        },
        revertAudio,
        /** Whether the audio on screen is the workflow's own, stored or just uploaded, rather than the organization's. */
        hasOwnAudio: (patch: ConfigurationPatch) => hasPath(applyConfigurationPatch(configuration.own, patch), GENERAL_LEAVES.ambientStorageKey),
        /** Called when an upload begins; the result puts the uploaded file in the form. */
        beginAudioUpload: () => {
            const begun = audioReverts.current;
            return (audio: Pick<AmbientNoiseConfiguration, "storage_key" | "storage_backend" | "original_filename">) => {
                if (audioReverts.current !== begun) return;
                unrevert(...CUSTOM_AUDIO_LEAVES);
                setters.setAmbientNoiseConfig((prev) => ({ ...prev, ...audio }));
            };
        },
        /** `patch` is what a save of the form would send now. */
        badgeOf: (patch: ConfigurationPatch) => (name: InheritableLeaf, formatBase?: (value: unknown) => string) => (
            <InheritedBadge
                path={GENERAL_LEAVES[name]}
                configuration={configuration}
                patch={patch}
                onRevert={() => name === "ambientStorageKey" ? revertAudio() : revertLeaf(name)}
                formatBase={formatBase}
            />
        ),
    };
}
