import { act, render, screen } from "@testing-library/react";
import { useState } from "react";
import { beforeEach, expect, it, vi } from "vitest";

import { useWorkflowStore } from "../stores/workflowStore";
import WorkflowSettingsPage from "./page";

const mocks = vi.hoisted(() => ({
    specs: { specs: [] as never[], bySpecName: new Map<string, never>(), loading: true },
    auth: { user: { id: "u" }, loading: false, redirectToLogin: () => undefined },
    params: { workflowId: "7" },
}));
vi.mock("@/client", async (original) => ({
    ...(await original<object>()),
    getWorkflowEffectiveConfigurationApiV1WorkflowWorkflowIdConfigurationEffectiveGet: vi.fn(async () => ({
        data: { effective: {}, own: {}, base: {}, warnings: [] },
    })),
    getWorkflowConfigurationEffectiveDefaultsApiV1OrganizationsWorkflowConfigurationEffectiveDefaultsGet: vi.fn(async () => ({ data: {} })),
    validateWorkflowApiV1WorkflowWorkflowIdValidatePost: vi.fn(async () => ({ data: { is_valid: true, errors: [] } })),
}));
vi.mock("@/client/sdk.gen", async (original) => ({
    ...(await original<object>()),
    getWorkflowApiV1WorkflowFetchWorkflowIdGet: vi.fn(async () => ({
        data: { id: 7, name: "Clinic bot", workflow_definition: { nodes: [], edges: [] }, template_context_variables: { customer: "Ada" } },
    })),
}));
vi.mock("next/navigation", () => ({ useParams: () => mocks.params, useRouter: () => ({ push: vi.fn() }) }));
vi.mock("@/lib/auth", () => ({ useAuth: () => mocks.auth }));
vi.mock("@/components/flow/renderer", () => ({ useNodeSpecs: () => mocks.specs }));
// Like the real forms, copies the stored values once, when it mounts.
vi.mock("./WorkflowSettingsSections", () => {
    const Form = ({ variables }: { variables: Record<string, string> }) => {
        const [copied] = useState(variables);
        return <output>{JSON.stringify(copied)}</output>;
    };
    return {
        WorkflowSettingsSections: ({ configurationState, templateContextVariables }: { configurationState: unknown; templateContextVariables: Record<string, string> }) =>
            configurationState ? <Form variables={templateContextVariables} /> : null,
    };
});

beforeEach(() => useWorkflowStore.getState().clearStore());

it("opens the forms on the stored template variables when the node catalog answers last", async () => {
    const { rerender } = render(<WorkflowSettingsPage />);
    await act(async () => {});
    mocks.specs = { ...mocks.specs, loading: false };
    await act(async () => { rerender(<WorkflowSettingsPage />); });
    expect((await screen.findByRole("status")).textContent).toBe(JSON.stringify({ customer: "Ada" }));
});
