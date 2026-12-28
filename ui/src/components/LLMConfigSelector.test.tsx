import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";

import { LLMConfigSelector } from "./LLMConfigSelector";

const property = (settings: object = {}) => ({ type: "string", ...settings });
const common = { provider: property(), model: property({ default: "m" }), api_key: property(), temperature: property() };

vi.mock("@/client/sdk.gen", () => ({
    getDefaultConfigurationsApiV1UserConfigurationsDefaultsGet: async () => ({
        data: {
            llm: {
                openai: { properties: common, required: ["api_key"] },
                speaches: { properties: { ...common, base_url: property({ default: "http://localhost:11434/v1" }) } },
                azure: { properties: { ...common, endpoint: property() }, required: ["api_key", "endpoint"] },
                aws_bedrock: { properties: { ...common, aws_access_key: property({ default: "" }), aws_region: property({ default: "us-east-1" }) } },
                google_vertex: { properties: { ...common, project_id: property() }, required: ["project_id"] },
            },
        },
    }),
}));

beforeEach(() => { Element.prototype.scrollIntoView = vi.fn(); });

async function offered(provider: string, storedProvider?: string) {
    render(<LLMConfigSelector
        provider={provider} storedProvider={storedProvider} onProviderChange={vi.fn()}
        model="m" onModelChange={vi.fn()} apiKey="" onApiKeyChange={vi.fn()}
    />);
    fireEvent.keyDown(screen.getAllByRole("combobox")[0], { key: "Enter" });
    return (await screen.findAllByRole("option")).map((option) => option.textContent);
}

it("offers only the providers that an API key alone can build", async () => {
    expect(await offered("openai")).toEqual(["openai", "speaches"]);
});

it("also offers the stored provider, whichever is selected now", async () => {
    expect(await offered("openai", "aws_bedrock")).toEqual(["openai", "speaches", "aws_bedrock"]);
});
