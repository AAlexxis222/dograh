import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { type ComponentType, type ReactNode, useEffect } from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { NodeSpec, ToolResponse, WorkflowVersionResponse } from '@/client/types.gen';
import type { FlowEdge, FlowNode } from '@/components/flow/types';

import RenderWorkflow from './RenderWorkflow';
import { useWorkflowStore } from './stores/workflowStore';

// The real editor, state hook, store and node and edge dialogs. Only the network,
// React Flow's drawing and the parts of other features are replaced.
const mocks = vi.hoisted(() => ({
    update: vi.fn(),
    versions: vi.fn(),
    specs: { specs: [] as NodeSpec[], bySpecName: new Map<string, NodeSpec>(), loading: false },
    router: { push: vi.fn(), replace: vi.fn() },
    query: new URLSearchParams('view=canvas'),
    flow: { getEdges: () => [], setNodes: () => {} },
    tools: [{
        id: 1, tool_uuid: 'crm', name: 'CRM', category: 'mcp', status: 'active', created_at: '2026-01-01T00:00:00Z',
        definition: { config: { discovered_tools: [{ name: 'find_contact' }, { name: 'add_note' }] } },
    }] as unknown as ToolResponse[],
}));
vi.mock('@xyflow/react/dist/style.css', () => ({}));
vi.mock('@xyflow/react', async (original) => ({
    ...(await original<object>()),
    ReactFlow: ({ nodes, edges, nodeTypes, edgeTypes, onInit }: {
        nodes: FlowNode[]; edges: FlowEdge[]; onInit: (instance: unknown) => void;
        nodeTypes: Record<string, ComponentType<FlowNode>>; edgeTypes: Record<string, ComponentType<FlowEdge>>;
    }) => {
        // eslint-disable-next-line react-hooks/exhaustive-deps
        useEffect(() => onInit({ getViewport: () => ({ x: 0, y: 0, zoom: 1 }), fitView: () => {} }), []);
        const Edge = edgeTypes.custom;
        return <>
            {nodes.map((node) => { const Node = nodeTypes[node.type]; return <Node key={node.id} {...node} />; })}
            {edges.map((edge) => <Edge key={edge.id} {...edge} />)}
        </>;
    },
    useReactFlow: () => mocks.flow,
    getSmoothStepPath: () => ['', 0, 0],
    BaseEdge: ({ id }: { id: string }) => <text data-testid={`Open ${id}`} />,
    EdgeLabelRenderer: () => null,
    NodeToolbar: () => null,
}));
vi.mock('@/components/flow/nodes/common/NodeContent', () => ({
    NodeContent: ({ nodeId, onDoubleClick }: { nodeId: string; onDoubleClick: () => void }) =>
        <div data-testid={`Open ${nodeId}`} onDoubleClick={onDoubleClick} />,
}));
vi.mock('next/navigation', () => ({ useRouter: () => mocks.router, useSearchParams: () => mocks.query }));
vi.mock('@/client', async (original) => ({
    ...(await original<object>()),
    getWorkflowEffectiveConfigurationApiV1WorkflowWorkflowIdConfigurationEffectiveGet: async () => ({ data: { effective: {}, own: {}, base: {}, warnings: [] } }),
    getWorkflowConfigurationEffectiveDefaultsApiV1OrganizationsWorkflowConfigurationEffectiveDefaultsGet: async () => ({ data: {} }),
    updateWorkflowApiV1WorkflowWorkflowIdPut: mocks.update,
    validateWorkflowApiV1WorkflowWorkflowIdValidatePost: async () => ({ data: { is_valid: true, errors: [] } }),
    getWorkflowVersionsApiV1WorkflowWorkflowIdVersionsGet: mocks.versions,
    listDocumentsApiV1KnowledgeBaseDocumentsGet: async () => ({ data: { documents: [] } }),
    listToolsApiV1ToolsGet: async () => ({ data: mocks.tools }),
    listRecordingsApiV1WorkflowRecordingsGet: async () => ({ data: { recordings: [] } }),
}));
vi.mock('@/components/flow/renderer', async (original) => ({ ...(await original<object>()), useNodeSpecs: () => mocks.specs }));
vi.mock('@/components/workflow-builder/useWorkflowBuilderEnabled', () => ({ useWorkflowBuilderEnabled: () => false }));
vi.mock('@/context/AppConfigContext', () => ({ useAppConfig: () => ({ config: {} }) }));
vi.mock('@/context/OnboardingContext', () => ({ useOnboarding: () => ({ hasCompletedAction: () => true }) }));
vi.mock('@/components/lead-forms/HireExpertNudge', () => ({ HireExpertNudge: () => null }));
vi.mock('@/components/flow/AddNodePanel', () => ({ default: () => null }));
vi.mock('./components/PhoneCallDialog', () => ({ PhoneCallDialog: () => null }));
vi.mock('./components/EditorSetup', () => ({ isEditorView: () => true, EditorSetup: () => null }));
vi.mock('./components/WorkflowTesterPanel', () => ({ WorkflowTesterPanel: () => null }));
vi.mock('./components/WorkflowVersionDiffDialog', () => ({ WorkflowVersionDiffDialog: () => null }));
vi.mock('./components/WorkflowEditorHeader', () => ({
    WorkflowEditorHeader: ({ onPublished }: { onPublished: () => void }): ReactNode => <button onClick={onPublished}>Published</button>,
}));

const spec: NodeSpec = {
    name: 'agentNode', display_name: 'Agent', description: '', category: 'call_node', icon: 'Circle',
    properties: [
        { name: 'prompt', display_name: 'Prompt', description: '', type: 'string' },
        { name: 'trigger_path', display_name: 'Path', description: '', type: 'string' },
        { name: 'tool_uuids', display_name: 'Tools', description: '', type: 'tool_refs' },
    ],
};
const node = (id: string): FlowNode => ({
    id, type: 'agentNode', position: { x: 0, y: 0 }, data: { name: id, prompt: `stored ${id}`, tool_uuids: ['crm'] },
});
const initialFlow = {
    nodes: [node('a'), node('b')],
    edges: [{ id: 'a-b', source: 'a', target: 'b', data: { label: '', condition: 'stored a-b' } }],
    viewport: { x: 0, y: 0, zoom: 1 },
};
const user = { id: 'u' };
const version = (number: number, status: string) => ({
    id: 100 + number, version_number: number, status, workflow_json: {}, created_at: '2026-01-01T00:00:00Z',
}) as WorkflowVersionResponse;

const store = () => useWorkflowStore.getState();
const open = (id: string) => act(async () => { fireEvent.doubleClick(screen.getByTestId(`Open ${id}`)); });
const press = (name: string) => act(async () => { fireEvent.click(screen.getByRole('button', { name })); });
const field = (index: number) => within(screen.getByRole('dialog')).getAllByRole('textbox')[index] as HTMLTextAreaElement;
const type = (index: number, value: string) => fireEvent.change(field(index), { target: { value } });
const lastSent = (): typeof initialFlow => mocks.update.mock.lastCall![0].body.workflow_definition;

/** Saves node a from its dialog and holds the answer: the canvas sent, with values the server minted. */
async function saveNodeA() {
    let answer: (value: unknown) => void = () => {};
    mocks.update.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
    await open('a');
    type(0, 'saved a');
    await press('Save');
    const sent = lastSent();
    const saved = {
        nodes: sent.nodes.map((item) => ({ ...item, data: { ...item.data, trigger_path: `path-${item.id}`, mcp_tool_filters: { crm: ['add_note'] } } })),
        edges: sent.edges.map((item) => ({ ...item, data: { ...item.data, label: `label-${item.id}` } })),
    };
    return () => act(async () => { answer({ data: { workflow_definition: saved, version_number: 21, version_status: 'draft' } }); });
}

async function openEditor() {
    render(<RenderWorkflow workflowId={12} initialWorkflowName="Agent" initialVersionNumber={21} initialVersionStatus="draft" initialFlow={initialFlow} user={user} />);
    await waitFor(() => screen.getByTestId('Open b'));
}

beforeEach(() => {
    store().clearStore();
    mocks.specs.specs = [spec];
    mocks.specs.bySpecName.set(spec.name, spec);
    mocks.update.mockReset().mockResolvedValue({ data: {} });
    mocks.versions.mockReset().mockResolvedValue({ data: [version(21, 'draft'), version(20, 'published')] });
});

// The fields by position in the dialog: the one typed in, and one the server fills.
describe.each([
    { dialog: 'node', id: 'b', typed: 0, minted: 1, mintedValue: 'path-b', sent: () => lastSent().nodes[1].data, savedAs: { prompt: 'being typed', trigger_path: 'path-b', mcp_tool_filters: { crm: ['add_note'] } }, edit: (text: string) => store().updateNode('b', { data: { ...node('b').data, prompt: text } }) },
    { dialog: 'edge', id: 'a-b', typed: 1, minted: 0, mintedValue: 'label-a-b', sent: () => lastSent().edges[0].data, savedAs: { condition: 'being typed', label: 'label-a-b' }, edit: (text: string) => store().updateEdge('a-b', { data: { label: '', condition: text } }) },
])('an open $dialog dialog', ({ id, typed, minted, mintedValue, sent, savedAs, edit }) => {
    it('keeps what is being typed when an earlier save answers, and takes what the server minted', async () => {
        await openEditor();
        const land = await saveNodeA();
        await open(id);
        type(typed, 'being typed');
        await land();
        expect(field(typed).value).toBe('being typed');
        expect(field(minted).value).toBe(mintedValue);
        await press('Save');
        expect(sent()).toMatchObject(savedAs);
    });

    it('stays open with what is being typed when the earlier save, the first since publishing, creates a draft', async () => {
        await openEditor();
        mocks.versions.mockResolvedValue({ data: [version(21, 'published')] });
        await press('Published');
        mocks.versions.mockResolvedValue({ data: [version(22, 'draft'), version(21, 'published')] });
        const land = await saveNodeA();
        await open(id);
        type(typed, 'being typed');
        await land();
        expect(mocks.versions).toHaveBeenCalledTimes(2);
        expect(field(typed).value).toBe('being typed');
    });

    it('follows undo and redo while nothing is typed in it', async () => {
        await openEditor();
        act(() => { edit('first'); edit('second'); });
        await open(id);
        act(() => store().undo());
        expect(field(typed).value).toBe('first');
        act(() => store().redo());
        expect(field(typed).value).toBe('second');
        await press('Cancel');
        expect(screen.queryByRole('dialog')).toBeNull();
    });

    it('shows the stored data when it was closed without saving and is opened again', async () => {
        await openEditor();
        await open(id);
        type(typed, 'discarded');
        await press('Cancel');
        if (screen.queryByRole('alertdialog')) await press('Discard');
        await open(id);
        expect(field(typed).value).toBe(`stored ${id}`);
    });
});

it('keeps the functions of an MCP server being chosen when an earlier save answers', async () => {
    await openEditor();
    const land = await saveNodeA();
    await open('b');
    fireEvent.mouseDown(screen.getByRole('tab', { name: 'MCP (1)' }));
    fireEvent.click(screen.getByRole('checkbox', { name: /find_contact/ }));
    await land();
    await press('Save');
    expect(lastSent().nodes[1].data).toMatchObject({ trigger_path: 'path-b', mcp_tool_filters: { crm: ['find_contact'] } });
});
