import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { ConfigurationPatch, SparseDocument } from "@/lib/workflowConfigurationLeaves";

import { SectionHarness } from "./sectionHarness";

vi.mock("@/lib/auth", () => ({ useAuth: () => ({ user: null, loading: false }) }));
vi.mock("@/context/OrgConfigContext", () => ({ useOrgConfig: () => ({ externalPbxIntegrationsEnabled: false }) }));
vi.mock("../components/EmbedDialog", () => ({ EmbedDialog: () => null }));
vi.mock("@/client/sdk.gen", async (original) => ({
    ...(await original<object>()),
    getAmbientNoiseUploadUrlApiV1WorkflowAmbientNoiseUploadUrlPost: vi.fn(async () => ({
        data: { upload_url: "http://storage.test/bucket/", upload_fields: { key: "up.wav" }, storage_key: "up.wav", storage_backend: "s3" },
    })),
}));
vi.stubGlobal("IntersectionObserver", class { observe() {} disconnect() {} });
vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true })));

const save = vi.fn<(patch: ConfigurationPatch) => void>();

const BASE = {
    ambient_noise_configuration: { enabled: true, volume: 0.3 },
    max_call_duration: 600,
    max_user_idle_timeout: 10,
    user_turn_stop_timeout: 4,
    smart_turn_stop_secs: 2,
    turn_start_strategy: "default",
    turn_start_min_words: 3,
    turn_stop_strategy: "transcription",
    context_compaction_enabled: false,
    tts_cache_enabled: false,
    call_dispositions: [],
    transcript_configuration: { include_end_timestamps: false },
    external_pbx_field_mappings: [],
    external_pbx_lead_headers: [],
};

const open = (own: SparseDocument, base: SparseDocument = {}) =>
    render(<SectionHarness section="general" base={{ ...BASE, ...base }} initialOwn={own} save={save} />);

const input = (label: RegExp) => screen.getByLabelText(label) as HTMLInputElement;
const type = (label: RegExp, value: string) => fireEvent.change(input(label), { target: { value } });
const toggle = (label: RegExp) => fireEvent.click(screen.getByLabelText(label));
const checked = (label: RegExp) => screen.getByLabelText(label).getAttribute("aria-checked");
const chosen = (label: RegExp) => screen.getByLabelText(label).textContent;
const choose = (label: RegExp, option: string) => {
    fireEvent.keyDown(screen.getByLabelText(label), { key: "Enter" });
    fireEvent.keyDown(screen.getByRole("option", { name: option }), { key: "Enter" });
};
const wayBack = () => screen.getByRole("button", { name: /use organization default/i });
/** The X beside the audio's file name, after its play button. */
const removeButton = (file: string) => screen.getByText(file).parentElement!.querySelectorAll("button")[1];
const removeAudio = (file: string) => fireEvent.click(removeButton(file));
const uploadButton = () => screen.queryByRole("button", { name: /upload audio file/i });
const upload = (container: HTMLElement, file = "new.wav") =>
    fireEvent.change(container.querySelector('input[type="file"]')!, { target: { files: [new File(["a"], file)] } });
const pressSave = () => act(async () => { fireEvent.click(screen.getByRole("button", { name: "Save General Settings" })); });

interface Case {
    name: string;
    own: SparseDocument;
    base?: SparseDocument;
    unset: string[][];
    shown: () => unknown;
    inherited: unknown;
    edit: () => void;
}

const numberCase = (key: string, label: RegExp, ownValue: number, base?: SparseDocument): Case => ({
    name: key,
    own: { [key]: ownValue },
    base,
    unset: [[key]],
    shown: () => input(label).value,
    inherited: String((base ?? BASE)[key as keyof typeof base]),
    edit: () => type(label, "8"),
});

const switchCase = (name: string, own: SparseDocument, path: string[], label: RegExp): Case => ({
    name,
    own,
    unset: [path],
    shown: () => checked(label),
    inherited: "false",
    edit: () => toggle(label),
});

const CASES: Case[] = [
    numberCase("max_call_duration", /Max Call Duration/, 900),
    numberCase("max_user_idle_timeout", /Max User Idle Timeout/, 30),
    numberCase("user_turn_stop_timeout", /User Turn Stop Timeout/, 7),
    numberCase("smart_turn_stop_secs", /Incomplete Turn Timeout/, 5, { ...BASE, turn_stop_strategy: "turn_analyzer" }),
    numberCase("turn_start_min_words", /Minimum Words/, 5, { ...BASE, turn_start_strategy: "min_words" }),
    {
        name: "turn_stop_strategy",
        own: { turn_stop_strategy: "turn_analyzer" },
        unset: [["turn_stop_strategy"]],
        shown: () => chosen(/Detection Strategy/),
        inherited: "Transcription-based",
        edit: () => choose(/Detection Strategy/, "Smart Turn Analyzer"),
    },
    {
        name: "turn_start_strategy",
        own: { turn_start_strategy: "min_words" },
        unset: [["turn_start_strategy"]],
        shown: () => chosen(/Interruption Strategy/),
        inherited: "Voice activity",
        edit: () => choose(/Interruption Strategy/, "Minimum words"),
    },
    switchCase("context_compaction_enabled", { context_compaction_enabled: true }, ["context_compaction_enabled"], /Enable Context Compaction/),
    switchCase("tts_cache_enabled", { tts_cache_enabled: true }, ["tts_cache_enabled"], /Enable Speech Caching/),
    switchCase(
        "transcript end timestamps",
        { transcript_configuration: { include_end_timestamps: true } },
        ["transcript_configuration", "include_end_timestamps"],
        /Enhanced Timestamped Transcript/,
    ),
    {
        ...switchCase(
            "ambient noise switch",
            { ambient_noise_configuration: { enabled: true } },
            ["ambient_noise_configuration", "enabled"],
            /Use Ambient Noise/,
        ),
        base: { ambient_noise_configuration: { enabled: false, volume: 0.3 } },
    },
    {
        name: "ambient noise volume",
        own: { ambient_noise_configuration: { volume: 0.9 } },
        unset: [["ambient_noise_configuration", "volume"]],
        shown: () => input(/^Volume$/).value,
        inherited: "0.3",
        edit: () => type(/^Volume$/, "0.5"),
    },
    {
        name: "call dispositions",
        own: { call_dispositions: [{ code: "sold", description: "Sold" }] },
        unset: [["call_dispositions"]],
        shown: () => checked(/Extract call disposition/),
        inherited: "false",
        edit: () => {
            toggle(/Extract call disposition/);
            fireEvent.click(screen.getByRole("button", { name: "Enable extraction" }));
        },
    },
];

const AUDIO_BASE = { ambient_noise_configuration: { enabled: true, volume: 0.3, storage_key: "org.wav", storage_backend: "s3", original_filename: "office.wav" } };
const AUDIO_OWN = { ambient_noise_configuration: { storage_key: "own.wav", storage_backend: "s3", original_filename: "mine.wav" } };
const AUDIO_UNSET = ["storage_key", "storage_backend", "original_filename"].map((leaf) => ["ambient_noise_configuration", leaf]);

/** What the last save sent, by the name of the leaf; it unset nothing. */
const sentAudio = () => {
    const { set, unset } = save.mock.lastCall![0];
    expect(unset).toEqual([]);
    return Object.fromEntries(set.map(({ path, value }) => [path.at(-1), value]));
};

beforeEach(() => {
    save.mockReset();
    Element.prototype.scrollIntoView = vi.fn();
});

describe("general settings taken from the organization", () => {
    it("marks what the workflow does not store and offers the way back on what it does", () => {
        open({});
        const inherited = screen.getAllByText("Inherited").length;
        expect(inherited).toBeGreaterThan(0);
        expect(screen.queryByRole("button", { name: /use organization default/i })).toBeNull();
    });

    it.each(CASES)("marks $name as the workflow's own, unsaved, once an inherited one is edited", (leaf) => {
        open({}, leaf.base);
        expect(screen.queryByText(/· unsaved/)).toBeNull();
        leaf.edit();
        expect(screen.queryAllByText("Custom · unsaved")).toHaveLength(1);
        expect(screen.queryByRole("button", { name: /use organization default/i })).toBeNull();
    });

    it("marks a stored value as inherited, unsaved, once emptied: the save unsets it", async () => {
        open({ user_turn_stop_timeout: 7 });
        expect(screen.queryByText(/· unsaved/)).toBeNull();
        type(/User Turn Stop Timeout/, "");
        expect(screen.queryAllByText("Inherited · unsaved")).toHaveLength(1);
        await pressSave();
        expect(save.mock.lastCall![0]).toEqual({ set: [], unset: [["user_turn_stop_timeout"]] });
    });

    it.each(CASES)("goes back on $name, sends only the unset and shows the organization value", async (leaf) => {
        open(leaf.own, leaf.base);
        fireEvent.click(wayBack());
        expect(leaf.shown()).toBe(leaf.inherited);
        screen.getByText("Inherited · unsaved");
        await pressSave();
        expect(save.mock.lastCall![0]).toEqual({ set: [], unset: leaf.unset });
        expect(leaf.shown()).toBe(leaf.inherited);
        expect(screen.queryByText("Inherited · unsaved")).toBeNull();
        expect(screen.queryByRole("button", { name: /use organization default/i })).toBeNull();
    });

    it.each(CASES)("drops the pending way back when $name is edited again", (leaf) => {
        open(leaf.own, leaf.base);
        fireEvent.click(wayBack());
        leaf.edit();
        expect(screen.queryByText("Inherited · unsaved")).toBeNull();
        wayBack();
    });

    it("returns the custom audio to the organization's, the three leaves together", async () => {
        open(AUDIO_OWN, AUDIO_BASE);
        fireEvent.click(wayBack());
        screen.getByText("office.wav");
        await pressSave();
        expect(save.mock.lastCall![0]).toEqual({ set: [], unset: AUDIO_UNSET });
        screen.getByText("office.wav");
    });

    it("names the organization's audio by its file name", () => {
        open(AUDIO_OWN, AUDIO_BASE);
        expect(wayBack().textContent).toBe("Use organization default (office.wav)");
    });

    it.each([
        ["the organization's audio", AUDIO_BASE, "office.wav"],
        ["the default ambience", undefined, "Using default office ambience"],
    ])("shows %s once the workflow's own is removed, which is the way back", async (_, base, shown) => {
        open(AUDIO_OWN, base);
        removeAudio("mine.wav");
        expect(screen.queryByText(shown)).not.toBeNull();
        expect(screen.queryByText("Inherited · unsaved")).not.toBeNull();
        await pressSave();
        expect(save.mock.lastCall![0]).toEqual({ set: [], unset: AUDIO_UNSET });
        screen.getByText(shown);
        expect(screen.queryByText("Inherited · unsaved")).toBeNull();
    });

    it("offers another file, and nothing to remove, beside the organization's audio", async () => {
        open(AUDIO_OWN, AUDIO_BASE);
        expect([removeButton("mine.wav") !== undefined, uploadButton()]).toEqual([true, null]);
        const besideTheOrganizations = () => [removeButton("office.wav") !== undefined, uploadButton() !== null];
        removeAudio("mine.wav");
        expect(besideTheOrganizations()).toEqual([false, true]);
        await pressSave();
        expect(besideTheOrganizations()).toEqual([false, true]);
    });

    it("saves an audio of its own over an inherited one, and drops it again before that", async () => {
        const { container } = open({}, AUDIO_BASE);
        expect(container.querySelector('input[type="file"]')).not.toBeNull();
        upload(container);
        await waitFor(() => screen.getByText("new.wav"));
        removeAudio("new.wav");
        screen.getByText("office.wav");
        expect((screen.getByRole("button", { name: "Save General Settings" }) as HTMLButtonElement).disabled).toBe(true);
        upload(container);
        await waitFor(() => screen.getByText("new.wav"));
        await pressSave();
        expect(sentAudio()).toEqual({ storage_key: "up.wav", storage_backend: "s3", original_filename: "new.wav" });
        expect([removeButton("new.wav") !== undefined, uploadButton()]).toEqual([true, null]);
    });

    it("stores the whole of an audio of its own that shares its backend and its name with the organization's", async () => {
        const { container } = open({}, AUDIO_BASE);
        upload(container, "office.wav");
        await waitFor(() => expect(removeButton("office.wav")).toBeDefined());
        await pressSave();
        expect(sentAudio()).toEqual({ storage_key: "up.wav", storage_backend: "s3", original_filename: "office.wav" });
    });

    it("has nothing to save when a workflow that stores no audio removes one", async () => {
        const { container } = open({});
        upload(container);
        await waitFor(() => screen.getByText("new.wav"));
        removeAudio("new.wav");
        screen.getByText("Using default office ambience");
        expect((screen.getByRole("button", { name: "Save General Settings" }) as HTMLButtonElement).disabled).toBe(true);
    });

    it.each([["no audio", undefined], ["its own audio", AUDIO_BASE]])(
        "saves an audio uploaded after going back in an organization with %s", async (_, base) => {
            const { container } = open(AUDIO_OWN, base);
            fireEvent.click(wayBack());
            expect(container.querySelector('input[type="file"]')).not.toBeNull();
            upload(container);
            await waitFor(() => screen.getByText("new.wav"));
            await pressSave();
            expect(save.mock.lastCall![0].unset).toEqual([]);
            // The backend is the one already stored, so it is not sent again.
            expect(save.mock.lastCall![0].set.map(({ value }) => value)).toEqual(["up.wav", "new.wav"]);
        },
    );

    it("posts the signed form to storage with the audio in it", async () => {
        const { container } = open({});
        await act(async () => { upload(container); });
        const [url, request] = vi.mocked(fetch).mock.lastCall!;
        expect([url, request?.method]).toEqual(["http://storage.test/bucket/", "POST"]);
        expect([...(request!.body as FormData).keys()]).toEqual(["key", "file"]);
    });

    it("offers no other way back while an upload is in flight, and shows the file once it lands", async () => {
        let land: (response: object) => void = () => {};
        vi.mocked(fetch).mockReturnValueOnce(new Promise((resolve) => { land = resolve as typeof land; }));
        const { container } = open(AUDIO_OWN, AUDIO_BASE);
        fireEvent.click(wayBack());
        await act(async () => { upload(container); });
        expect(removeButton("office.wav")).toBeUndefined();
        expect(screen.queryByRole("button", { name: /use organization default/i })).toBeNull();
        await act(async () => { land({ ok: true }); });
        screen.getByText("new.wav");
    });
});
