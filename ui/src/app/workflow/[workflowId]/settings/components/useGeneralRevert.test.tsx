import { act, renderHook } from "@testing-library/react";
import { expect, it, vi } from "vitest";

import { resolveWorkflowConfigurations } from "@/types/workflow-configurations";

import { type GeneralSetters, useGeneralRevert } from "./useGeneralRevert";

const own = { ambient_noise_configuration: { storage_key: "own.wav", storage_backend: "s3", original_filename: "mine.wav" } };
const configuration = resolveWorkflowConfigurations({ effective: own, own, base: {} });
const uploaded = { storage_key: "up.wav", storage_backend: "s3", original_filename: "new.wav" };

it.each([
    ["puts an uploaded audio in the form", false, 1],
    ["drops an uploaded audio when a way back was chosen after the upload began", true, 0],
])("%s", (_, goBack, shown) => {
    const setAmbientNoiseConfig = vi.fn();
    const { result } = renderHook(() => useGeneralRevert(configuration, { setAmbientNoiseConfig } as unknown as GeneralSetters));
    const showUploadedAudio = result.current.beginAudioUpload();
    if (goBack) act(() => result.current.revertAudio());
    setAmbientNoiseConfig.mockClear();
    act(() => showUploadedAudio(uploaded));
    expect(setAmbientNoiseConfig).toHaveBeenCalledTimes(shown);
    expect(result.current.reverted.size).toBe(goBack ? 3 : 0);
});
