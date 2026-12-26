import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import type { ConfigurationPatch } from "@/lib/workflowConfigurationLeaves";

import type { ConfigurationSpec, ModelConnectionCatalog, ProviderConnection } from "./types";
import { useModelConnections } from "./useModelConnections";
import { useWorkflowModelOverride } from "./useWorkflowModelOverride";
import { customOverride, type WorkflowModelSettings } from "./workflowModelOverride";

vi.mock("./useModelConnections", () => ({ useModelConnections: vi.fn() }));

const service = (field: string) => ({ openai: { credential_fields: {}, connection_fields: {}, settings_schema: { properties: { [field]: { type: "string" } } } } });
const catalog: ModelConnectionCatalog = { services: { llm: service("model"), stt: service("model"), tts: service("voice") } };
const connections: ProviderConnection[] = [{ uuid: "account", name: "OpenAI", provider: "openai", connection_settings: {}, configured_credentials: ["api_key"], is_active: true, revision: 1 }];
const selection = (settings: Record<string, string>) => ({ provider_connection_uuid: "account", settings });
const start: ConfigurationSpec = {
    version: 3, mode: "pipeline", llm: selection({ model: "m0" }), stt: selection({ model: "s0" }), tts: selection({ voice: "v0" }), embeddings: null,
};
const stored = (spec: ConfigurationSpec): WorkflowModelSettings => ({ model_configuration_override: customOverride(spec) });

beforeEach(() => {
    vi.useFakeTimers();
    vi.mocked(useModelConnections).mockReturnValue({ catalog, connections, configurations: [], defaultUuid: null, loading: false, error: null, reload: vi.fn(), addConnection: vi.fn() });
});
afterEach(() => { vi.useRealTimers(); });

/** The hook on a workflow with custom settings, with every save held until the test settles it. */
function renderModel() {
    const saves: Array<{ sent: unknown; settle: (error?: Error) => void }> = [];
    const onSave = (patch: ConfigurationPatch) => new Promise<void>((resolve, reject) => {
        saves.push({ sent: patch.set[0].value, settle: (error) => (error ? reject(error) : resolve()) });
    });
    const hook = renderHook((workflowConfigurations: WorkflowModelSettings) => useWorkflowModelOverride({ workflowConfigurations, onSave }), { initialProps: stored(start) });
    const shown = () => hook.result.current.configuration as ConfigurationSpec;
    /** Edits what is shown, as the fields do, and lets the autosave fire. */
    const edit = (change: Partial<ConfigurationSpec>) => act(async () => {
        hook.result.current.edit({ ...shown(), ...change });
        await vi.advanceTimersByTimeAsync(400);
    });
    /** The save lands: its re-read reaches the hook, then its promise settles. */
    const land = async (index: number, spec: ConfigurationSpec) => {
        hook.rerender(stored(spec));
        await act(async () => { saves[index].settle(); });
    };
    return { ...hook, saves, shown, edit, land };
}

const [llm, tts, stt] = [selection({ model: "A" }), selection({ voice: "B" }), selection({ model: "C" })];

it("keeps an edit that is being sent when an earlier save lands, and builds the next one on it", async () => {
    const { result, saves, shown, edit, land } = renderModel();
    await edit({ llm });
    await edit({ tts });
    expect(saves).toHaveLength(1);
    await land(0, { ...start, llm });
    expect(saves).toHaveLength(2);
    expect(shown().tts).toEqual(tts);

    await edit({ stt });
    await land(1, { ...start, llm, tts });
    expect(shown().stt).toEqual(stt);
    expect(saves[2].sent).toEqual(customOverride({ ...start, llm, tts, stt }));
    await land(2, { ...start, llm, tts, stt });
    expect(result.current.edited).toBe(false);
    expect(result.current.pendingSave).toBe(false);
});

it("keeps an edit through another section's re-read, and offers to retry it when its save fails", async () => {
    const { result, rerender, saves, shown, edit } = renderModel();
    await edit({ llm });
    rerender(stored(start));
    expect(shown().llm).toEqual(llm);
    await act(async () => { saves[0].settle(new Error("Provider connection not found")); });
    expect(shown().llm).toEqual(llm);
    expect(result.current.dirty).toBe(true);
    await act(async () => { result.current.retry(); });
    expect(saves[1].sent).toEqual(customOverride({ ...start, llm }));
});

it("drops a failed edit once a later one built on it is saved", async () => {
    const { result, saves, edit, land, unmount } = renderModel();
    await edit({ llm });
    await edit({ tts });
    await act(async () => { saves[0].settle(new Error("Timeout")); });
    await land(1, { ...start, llm, tts });
    expect(result.current.edited).toBe(false);
    expect(result.current.error).toBeNull();
    unmount();
    expect(saves).toHaveLength(2);
});
